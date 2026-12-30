use super::fitter::fits_trivially;
use super::structure::insert_point;
use super::{ReplaceStep, Step, Transform};
use crate::model::{Fragment, Node, NodeType, ResolvedPos, Result, Slice};

/// How far a replacement can reach out from the given range.
#[derive(Clone, Copy, PartialEq)]
enum Target {
    /// The whole nodes at a depth.
    Covering(usize),
    /// From before the node at a depth to the end of the range.
    From(usize),
}

impl Target {
    fn depth(self) -> usize {
        let (Target::Covering(depth) | Target::From(depth)) = self;
        depth
    }
}

fn defines_content(ty: &NodeType) -> bool {
    ty.spec.defining || ty.spec.defining_for_content
}

impl Transform {
    /// Replaces a range the way a user expects from a paste, which may cover more than the given range.
    pub fn replace_range(&mut self, mut from: usize, mut to: usize, slice: &Slice) -> Result<()> {
        if slice.size() == 0 {
            return self.delete_range(from, to);
        }
        let start = self.doc().resolve(from)?;
        let end = self.doc().resolve(to)?;
        if fits_trivially(&start, &end, slice) {
            return self.step(Step::Replace(ReplaceStep {
                from,
                to,
                slice: slice.clone(),
                structure: false,
            }));
        }
        let mut covered = covered_depths(&start, &end);
        // The whole document cannot be replaced.
        if covered.last() == Some(&0) {
            covered.pop();
        }
        let mut preferred_target = Target::From(start.depth() + 1);
        let mut targets = vec![preferred_target];
        targets.extend(covered.into_iter().map(Target::Covering));
        // Prefer a covering depth that is not outside of a defining node, and add the depths that `from`
        // is at the start of.
        for (above, depth) in (1..=start.depth()).rev().enumerate() {
            let spec = &start.node(depth).ty().spec;
            if spec.defining || spec.defining_as_context || spec.isolating {
                break;
            }
            if targets.contains(&Target::Covering(depth)) {
                preferred_target = Target::Covering(depth);
            } else if start.before(depth)? + above + 1 == start.pos() {
                targets.insert(1, Target::From(depth));
            }
        }
        let preferred_index = targets
            .iter()
            .position(|target| *target == preferred_target);
        let preferred_index = preferred_index.expect("it is one of the targets");

        let mut left_nodes: Vec<Option<&Node>> = Vec::new();
        let mut content = &slice.content;
        for _ in 0..=slice.open_start {
            let node = content.first_child();
            left_nodes.push(node);
            content = node.map_or(content, |node| node.content());
        }
        // Cover the defining textblocks directly above, possibly past a textblock that is not defining.
        let mut preferred_depth = slice.open_start;
        for depth in (0..slice.open_start).rev() {
            let Some(node) = left_nodes[depth] else { break };
            let defines = defines_content(node.ty());
            if defines && !node.same_markup(start.node(preferred_target.depth() - 1)) {
                preferred_depth = depth;
            } else if defines || !node.ty().is_textblock() {
                break;
            }
        }

        // Try each depth of the slice at each target, starting with the preferred ones.
        for depth in (0..=slice.open_start).rev() {
            let open_depth = (depth + preferred_depth + 1) % (slice.open_start + 1);
            let Some(insert) = left_nodes[open_depth] else {
                continue;
            };
            for offset in 0..targets.len() {
                let target = targets[(offset + preferred_index) % targets.len()];
                let parent = start.node(target.depth() - 1);
                let index = start.index(target.depth() - 1);
                if parent.can_replace_with(index, index, insert.type_id(), insert.marks()) {
                    let to = match target {
                        Target::Covering(depth) => end.after(depth)?,
                        Target::From(_) => to,
                    };
                    let closed =
                        close_fragment(&slice.content, 0, slice.open_start, open_depth, None);
                    let slice = Slice::new(closed, open_depth, slice.open_end);
                    return self.replace(start.before(target.depth())?, to, &slice);
                }
            }
        }

        let start_steps = self.steps().len();
        for target in targets.into_iter().rev() {
            self.replace(from, to, slice)?;
            if self.steps().len() > start_steps {
                break;
            }
            if let Target::Covering(depth) = target {
                from = start.before(depth)?;
                to = end.after(depth)?;
            }
        }
        Ok(())
    }

    /// Replaces a range by a node, which goes next to its parent when `from` is at the edge of it.
    pub fn replace_range_with(&mut self, mut from: usize, mut to: usize, node: Node) -> Result<()> {
        if !node.ty().is_inline()
            && from == to
            && self.doc().resolve(from)?.parent().content().size() > 0
        {
            if let Some(point) = insert_point(self.doc(), from, node.type_id())? {
                (from, to) = (point, point);
            }
        }
        self.replace_range(from, to, &Slice::closed(Fragment::from_node(node)))
    }

    /// Deletes a range, and the nodes around it that it covers.
    pub fn delete_range(&mut self, mut from: usize, mut to: usize) -> Result<()> {
        let mut start = self.doc().resolve(from)?;
        let mut end = self.doc().resolve(to)?;

        // From the start of one textblock to the start of another: move out of the start of both.
        if start.parent().ty().is_textblock()
            && end.parent().ty().is_textblock()
            && start.start(start.depth()) != end.start(end.depth())
            && start.parent_offset() == 0
            && end.parent_offset() == 0
        {
            let shared = start.shared_depth(to);
            let isolated = |pos: &ResolvedPos| {
                (shared + 1..=pos.depth()).any(|depth| pos.node(depth).ty().spec.isolating)
            };
            if !isolated(&start) && !isolated(&end) {
                from = leave_starts(&start, from)?;
                to = leave_starts(&end, to)?;
                start = self.doc().resolve(from)?;
                end = self.doc().resolve(to)?;
            }
        }

        let covered = covered_depths(&start, &end);
        for (index, &depth) in covered.iter().enumerate() {
            let last = index == covered.len() - 1;
            let node = start.node(depth);
            let content = node.schema().content_match(node.type_id());
            if (last && depth == 0) || content.valid_end() {
                return self.delete(start.start(depth), end.end(depth));
            }
            if depth > 0
                && (last
                    || start.node(depth - 1).can_replace(
                        start.index(depth - 1),
                        end.index_after(depth - 1),
                        &Fragment::default(),
                    ))
            {
                return self.delete(start.before(depth)?, end.after(depth)?);
            }
        }
        for depth in 1..=start.depth().min(end.depth()) {
            let parent = depth - 1;
            if from - start.start(depth) == start.depth() - depth
                && to > start.end(depth)
                && end.end(depth) - to != end.depth() - depth
                && start.start(parent) == end.start(parent)
                && start.node(parent).can_replace(
                    start.index(parent),
                    end.index(parent),
                    &Fragment::default(),
                )
            {
                return self.delete(start.before(depth)?, to);
            }
        }
        self.delete(from, to)
    }
}

/// Moves a position before all nodes that it is at the start of.
fn leave_starts(at: &ResolvedPos, mut pos: usize) -> Result<usize> {
    for depth in (1..=at.depth()).rev() {
        if pos != at.start(depth) {
            break;
        }
        pos = at.before(depth)?;
    }
    Ok(pos)
}

fn close_fragment(
    fragment: &Fragment,
    depth: usize,
    old_open: usize,
    new_open: usize,
    parent: Option<&Node>,
) -> Fragment {
    let mut result = fragment.clone();
    if let Some(first) = fragment.first_child().filter(|_| depth < old_open) {
        let inner = close_fragment(first.content(), depth + 1, old_open, new_open, Some(first));
        result = result.replace_child(0, first.copy(inner));
    }
    match parent {
        Some(parent) if depth > new_open => {
            let content = parent.content_match_at(0);
            let before = content.fill_before(&result, false, 0);
            let start = before.expect("content can be completed").append(&result);
            let after = content
                .match_nodes(start.nodes())
                .and_then(|end| end.fill_to_end());
            start.append(&after.expect("content can be completed"))
        }
        _ => result,
    }
}

/// The depths at which the range covers the whole content of the nodes, the deepest first.
fn covered_depths(from: &ResolvedPos, to: &ResolvedPos) -> Vec<usize> {
    let mut result = Vec::new();
    for depth in (0..=from.depth().min(to.depth())).rev() {
        let start = from.start(depth);
        if start + (from.depth() - depth) < from.pos()
            || to.end(depth) > to.pos() + (to.depth() - depth)
            || from.node(depth).ty().spec.isolating
            || to.node(depth).ty().spec.isolating
        {
            break;
        }
        let siblings = depth == from.depth()
            && depth == to.depth()
            && from.parent().ty().inline_content()
            && to.parent().ty().inline_content()
            && depth > 0
            && to.start(depth - 1) + 1 == start;
        if start == to.start(depth) || siblings {
            result.push(depth);
        }
    }
    result
}
