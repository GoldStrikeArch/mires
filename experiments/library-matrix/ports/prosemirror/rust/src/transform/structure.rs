use std::rc::Rc;

use super::{ReplaceAroundStep, ReplaceStep, Step, Transform};
use crate::model::{
    Attrs, Error, Fragment, Mark, Node, NodeRange, NodeTypeId, Result, Schema, Slice, Whitespace,
};

/// A type of node to create, with its attributes.
#[derive(Clone)]
pub struct NodeSpecifier {
    pub ty: NodeTypeId,
    pub attrs: Option<Attrs>,
}

impl NodeSpecifier {
    pub fn new(ty: NodeTypeId) -> Self {
        NodeSpecifier { ty, attrs: None }
    }

    fn create(&self, schema: &Rc<Schema>, content: Fragment) -> Result<Node> {
        schema.create(self.ty, self.attrs.as_ref(), content, &[])
    }
}

fn can_cut(node: &Node, start: usize, end: usize) -> bool {
    let empty = Fragment::default();
    (start == 0 || node.can_replace(start, node.child_count(), &empty))
        && (end == node.child_count() || node.can_replace(0, end, &empty))
}

/// The depth that the content of a range can be lifted to.
pub fn lift_target(range: &NodeRange) -> Option<usize> {
    let content = range.parent().content();
    let content = content.cut_by_index(range.start_index(), range.end_index());
    let (mut content_before, mut content_after) = (0, 0);
    for depth in (0..=range.depth).rev() {
        let node = range.from.node(depth);
        let index = range.from.index(depth) + content_before;
        let end_index = range.to.index_after(depth) - content_after;
        if depth < range.depth && node.can_replace(index, end_index, &content) {
            return Some(depth);
        }
        if depth == 0 || node.ty().spec.isolating || !can_cut(node, index, end_index) {
            break;
        }
        if index > 0 {
            content_before = 1;
        }
        if end_index < node.child_count() {
            content_after = 1;
        }
    }
    None
}

/// The wrappers that let a node of type `ty` be put around a range, including that node.
pub fn find_wrapping(
    range: &NodeRange,
    ty: NodeTypeId,
    attrs: Option<Attrs>,
) -> Option<Vec<NodeSpecifier>> {
    let parent = range.parent();
    let (start, end) = (range.start_index(), range.end_index());
    let around = parent.content_match_at(start).find_wrapping(ty)?;
    let outer = around.first().copied().unwrap_or(ty);
    if !parent.can_replace_with(start, end, outer, &[]) {
        return None;
    }

    let schema = parent.schema();
    let inside = schema
        .content_match(ty)
        .find_wrapping(parent.child(start).type_id())?;
    let last = inside.last().copied().unwrap_or(ty);
    let content = &parent.content().nodes()[start..end];
    if !schema.content_match(last).match_nodes(content)?.valid_end() {
        return None;
    }

    let around = around.iter().copied().map(NodeSpecifier::new);
    let inside = inside.iter().copied().map(NodeSpecifier::new);
    let wrapper = std::iter::once(NodeSpecifier { ty, attrs });
    Some(around.chain(wrapper).chain(inside).collect())
}

/// What happens to line breaks when content moves between nodes that treat them differently.
#[derive(Clone, Copy, PartialEq)]
enum LinebreakConversion {
    None,
    ToNewlines,
    ToNodes,
}

fn linebreak_conversion(schema: &Rc<Schema>, ty: NodeTypeId) -> LinebreakConversion {
    let Some(replacement) = schema.linebreak_replacement() else {
        return LinebreakConversion::None;
    };
    let pre = schema.node_type(ty).whitespace() == Whitespace::Pre;
    let supported = schema.content_match(ty).match_type(replacement).is_some();
    match (pre, supported) {
        (true, false) => LinebreakConversion::ToNewlines,
        (false, true) => LinebreakConversion::ToNodes,
        _ => LinebreakConversion::None,
    }
}

fn can_change_type(doc: &Node, pos: usize, ty: NodeTypeId) -> Result<bool> {
    let at = doc.resolve(pos)?;
    let index = at.parent_index();
    Ok(at.parent().can_replace_with(index, index + 1, ty, &[]))
}

/// Whether the node at `pos` can be split `depth` levels up. `types_after` overrides the types after the
/// split, the outermost first.
pub fn can_split(
    doc: &Node,
    pos: usize,
    depth: usize,
    types_after: &[Option<NodeSpecifier>],
) -> Result<bool> {
    let at = doc.resolve(pos)?;
    let Some(base) = at.depth().checked_sub(depth) else {
        return Ok(false);
    };
    let schema = doc.schema();
    let empty = Fragment::default();
    let type_after = |index: usize| types_after.get(index).and_then(Option::as_ref);
    let parent = at.parent();
    let index = at.parent_index();
    let inner = types_after.last().and_then(Option::as_ref);
    let inner = inner.map_or(parent.type_id(), |inner| inner.ty);
    let rest = parent.content().cut_by_index(index, parent.child_count());
    if parent.ty().spec.isolating
        || !parent.can_replace(index, parent.child_count(), &empty)
        || !schema.valid_content(inner, &rest)
    {
        return Ok(false);
    }
    for depth in (base + 1..at.depth()).rev() {
        let node = at.node(depth);
        let index = at.index(depth);
        if node.ty().spec.isolating {
            return Ok(false);
        }
        let mut rest = node.content().cut_by_index(index, node.child_count());
        let level = depth - base - 1;
        if let Some(override_child) = type_after(level + 1) {
            rest = rest.replace_child(0, override_child.create(schema, Fragment::default())?);
        }
        let after = type_after(level).map_or(node.type_id(), |after| after.ty);
        if !node.can_replace(index + 1, node.child_count(), &empty)
            || !schema.valid_content(after, &rest)
        {
            return Ok(false);
        }
    }
    let index = at.index_after(base);
    let base_type = type_after(0).map_or_else(|| at.node(base + 1).type_id(), |after| after.ty);
    Ok(at.node(base).can_replace_with(index, index, base_type, &[]))
}

pub fn can_join(doc: &Node, pos: usize) -> Result<bool> {
    let at = doc.resolve(pos)?;
    let index = at.parent_index();
    let empty = Fragment::default();
    Ok(
        joinable(at.node_before().as_ref(), at.node_after().as_ref())
            && at.parent().can_replace(index, index + 1, &empty),
    )
}

fn can_append_with_substituted_linebreaks(a: &Node, b: &Node) -> bool {
    let schema = a.schema();
    let mut state = a.content_match_at(a.child_count());
    for child in b.content().nodes() {
        let ty = if schema.linebreak_replacement() == Some(child.type_id()) {
            schema.text_type()
        } else {
            child.type_id()
        };
        match state.match_type(ty) {
            Some(next) if a.ty().allows_marks(child.marks()) => state = next,
            _ => return false,
        }
    }
    state.valid_end()
}

fn joinable(a: Option<&Node>, b: Option<&Node>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => !a.is_leaf() && can_append_with_substituted_linebreaks(a, b),
        _ => false,
    }
}

/// The nearest position at or above `pos` where two blocks that are not textblocks can be joined. With a
/// `dir` below zero it looks before the ancestors, else after them.
pub fn join_point(doc: &Node, pos: usize, dir: i32) -> Result<Option<usize>> {
    let at = doc.resolve(pos)?;
    let mut point = pos;
    for depth in (0..=at.depth()).rev() {
        let mut index = at.index(depth);
        let node = at.node(depth);
        let (before, after) = if depth == at.depth() {
            (at.node_before(), at.node_after())
        } else if dir > 0 {
            index += 1;
            (
                Some(at.node(depth + 1).clone()),
                node.maybe_child(index).cloned(),
            )
        } else {
            let before = index.checked_sub(1).map(|index| node.child(index).clone());
            (before, Some(at.node(depth + 1).clone()))
        };
        let textblock = before
            .as_ref()
            .is_some_and(|before| before.ty().is_textblock());
        if !textblock
            && joinable(before.as_ref(), after.as_ref())
            && node.can_replace(index, index + 1, &Fragment::default())
        {
            return Ok(Some(point));
        }
        if depth > 0 {
            point = if dir < 0 {
                at.before(depth)?
            } else {
                at.after(depth)?
            };
        }
    }
    Ok(None)
}

/// A position near `pos` where a node of type `ty` can be inserted, searching upwards at the edge of
/// parents.
pub fn insert_point(doc: &Node, pos: usize, ty: NodeTypeId) -> Result<Option<usize>> {
    let at = doc.resolve(pos)?;
    let index = at.parent_index();
    if at.parent().can_replace_with(index, index, ty, &[]) {
        return Ok(Some(pos));
    }
    if at.parent_offset() == 0 {
        for depth in (0..at.depth()).rev() {
            let index = at.index(depth);
            if at.node(depth).can_replace_with(index, index, ty, &[]) {
                return at.before(depth + 1).map(Some);
            }
            if index > 0 {
                return Ok(None);
            }
        }
    }
    if at.parent_offset() == at.parent().content().size() {
        for depth in (0..at.depth()).rev() {
            let index = at.index_after(depth);
            if at.node(depth).can_replace_with(index, index, ty, &[]) {
                return at.after(depth + 1).map(Some);
            }
            if index < at.node(depth).child_count() {
                return Ok(None);
            }
        }
    }
    Ok(None)
}

/// Where a dropped slice goes: the closest position around `pos` that accepts it, if necessary wrapped.
pub fn drop_point(doc: &Node, pos: usize, slice: &Slice) -> Result<Option<usize>> {
    let at = doc.resolve(pos)?;
    if slice.content.size() == 0 {
        return Ok(Some(pos));
    }
    let mut content = &slice.content;
    for _ in 0..slice.open_start {
        content = content
            .first_child()
            .expect("the slice is open here")
            .content();
    }
    let passes: &[bool] = if slice.open_start == 0 && slice.size() > 0 {
        &[false, true]
    } else {
        &[false]
    };
    for &wrapping in passes {
        for depth in (0..=at.depth()).rev() {
            let nearest = if depth == at.depth() {
                0
            } else if at.pos() * 2 <= at.start(depth + 1) + at.end(depth + 1) {
                -1
            } else {
                1
            };
            let parent = at.node(depth);
            let biases: &[i32] = if nearest == 0 {
                &[0]
            } else {
                &[nearest, -nearest]
            };
            for &bias in biases {
                let index = at.index(depth) + usize::from(bias > 0);
                let fits = if wrapping {
                    let first = content.first_child().expect("the slice is not empty");
                    let types = parent
                        .content_match_at(index)
                        .find_wrapping(first.type_id());
                    let outer = types.and_then(|types| types.first().copied());
                    outer.is_some_and(|outer| parent.can_replace_with(index, index, outer, &[]))
                } else {
                    parent.can_replace(index, index, content)
                };
                if fits {
                    return Ok(Some(match bias {
                        0 => at.pos(),
                        -1 => at.before(depth + 1)?,
                        _ => at.after(depth + 1)?,
                    }));
                }
            }
        }
    }
    Ok(None)
}

impl Transform {
    /// Moves the content of a range out of its parents up to depth `target`, splitting them where needed.
    pub fn lift(&mut self, range: &NodeRange, target: usize) -> Result<()> {
        let NodeRange { from, to, depth } = range;
        let gap_from = from.before(depth + 1)?;
        let gap_to = to.after(depth + 1)?;
        let (mut start, mut end) = (gap_from, gap_to);

        let mut before = Fragment::default();
        let mut open_start = 0;
        for depth in (target + 1..=*depth).rev() {
            if open_start > 0 || from.index(depth) > 0 {
                before = Fragment::from_node(from.node(depth).copy(before));
                open_start += 1;
            } else {
                start -= 1;
            }
        }
        let mut after = Fragment::default();
        let mut open_end = 0;
        for depth in (target + 1..=*depth).rev() {
            if open_end > 0 || to.after(depth + 1)? < to.end(depth) {
                after = Fragment::from_node(to.node(depth).copy(after));
                open_end += 1;
            } else {
                end += 1;
            }
        }
        self.step(Step::ReplaceAround(ReplaceAroundStep {
            from: start,
            to: end,
            gap_from,
            gap_to,
            insert: before.size() - open_start,
            slice: Slice::new(before.append(&after), open_start, open_end),
            structure: true,
        }))
    }

    /// Wraps a range in nodes, the outermost first.
    pub fn wrap(&mut self, range: &NodeRange, wrappers: &[NodeSpecifier]) -> Result<()> {
        let schema = self.doc().schema();
        let mut content = Fragment::default();
        for wrapper in wrappers.iter().rev() {
            if content.size() > 0 {
                let end = schema
                    .content_match(wrapper.ty)
                    .match_nodes(content.nodes());
                if !end.is_some_and(|end| end.valid_end()) {
                    return Err(Error::range(
                        "Wrapper type given to Transform.wrap does not form valid content of its parent wrapper",
                    ));
                }
            }
            content = Fragment::from_node(wrapper.create(schema, content)?);
        }
        let (from, to) = (range.start()?, range.end()?);
        self.step(Step::ReplaceAround(ReplaceAroundStep {
            from,
            to,
            gap_from: from,
            gap_to: to,
            slice: Slice::closed(content),
            insert: wrappers.len(),
            structure: true,
        }))
    }

    /// Changes the textblocks in a range to another type of textblock.
    pub fn set_block_type(
        &mut self,
        from: usize,
        to: usize,
        ty: NodeTypeId,
        attrs: Option<&Attrs>,
    ) -> Result<()> {
        let doc = self.doc().clone();
        if !doc.schema().node_type(ty).is_textblock() {
            return Err(Error::range(
                "Type given to setBlockType should be a textblock",
            ));
        }
        let map_from = self.steps().len();
        let mut result = Ok(());
        doc.nodes_between(from, to, &mut |node, pos, _| {
            if result.is_err() || !node.ty().is_textblock() || node.has_markup(ty, attrs) {
                return result.is_ok();
            }
            let current = self.map_since(map_from, pos, 1);
            match can_change_type(self.doc(), current, ty) {
                Ok(false) => true,
                Ok(true) => {
                    result = self.change_block_type(node, pos, ty, attrs, map_from);
                    false
                }
                Err(error) => {
                    result = Err(error);
                    false
                }
            }
        });
        result
    }

    /// Maps a position through the steps from `map_from` on.
    fn map_since(&self, map_from: usize, pos: usize, assoc: i32) -> usize {
        self.mapping().slice(map_from).map(pos, assoc)
    }

    fn change_block_type(
        &mut self,
        node: &Node,
        pos: usize,
        ty: NodeTypeId,
        attrs: Option<&Attrs>,
        map_from: usize,
    ) -> Result<()> {
        let schema = node.schema();
        let conversion = linebreak_conversion(schema, ty);
        if conversion == LinebreakConversion::ToNewlines {
            self.replace_linebreaks(node, pos, map_from)?;
        }
        self.clear_incompatible(
            self.map_since(map_from, pos, 1),
            ty,
            schema.content_match(ty).id,
            conversion == LinebreakConversion::None,
        )?;
        let from = self.map_since(map_from, pos, 1);
        let to = self.map_since(map_from, pos + node.node_size(), 1);
        let updated = schema.create(ty, attrs, Fragment::default(), node.marks())?;
        self.replace_markup(from, to, updated)?;
        if conversion == LinebreakConversion::ToNodes {
            self.replace_newlines(node, pos, map_from)?;
        }
        Ok(())
    }

    /// Replaces the node between two positions by one without content, which takes over its content.
    fn replace_markup(&mut self, from: usize, to: usize, updated: Node) -> Result<()> {
        self.step(Step::ReplaceAround(ReplaceAroundStep {
            from,
            to,
            gap_from: from + 1,
            gap_to: to - 1,
            slice: Slice::closed(Fragment::from_node(updated)),
            insert: 1,
            structure: true,
        }))
    }

    /// Replaces the newlines in the text of a node by line break nodes.
    fn replace_newlines(&mut self, node: &Node, pos: usize, map_from: usize) -> Result<()> {
        let schema = node.schema();
        let mut offset = pos + 1;
        for child in node.content().nodes() {
            let mut unit = offset;
            for char in child
                .text()
                .into_iter()
                .flat_map(|text| text.as_str().chars())
            {
                if matches!(char, '\n' | '\r') {
                    let ty = schema
                        .linebreak_replacement()
                        .expect("there is a conversion");
                    let linebreak = schema.create(ty, None, Fragment::default(), &[])?;
                    let start = self.map_since(map_from, unit, 1);
                    self.replace_with(start, start + 1, linebreak)?;
                }
                unit += char.len_utf16();
            }
            offset += child.node_size();
        }
        Ok(())
    }

    /// Replaces the line break nodes in a node by newlines.
    fn replace_linebreaks(&mut self, node: &Node, pos: usize, map_from: usize) -> Result<()> {
        let schema = node.schema();
        let mut offset = pos + 1;
        for child in node.content().nodes() {
            if schema.linebreak_replacement() == Some(child.type_id()) {
                let start = self.map_since(map_from, offset, 1);
                self.replace_with(start, start + 1, schema.text("\n".into(), &[])?)?;
            }
            offset += child.node_size();
        }
        Ok(())
    }

    /// Changes the type, attributes and marks of the node at `pos`. Without a type or marks, it keeps its
    /// own.
    pub fn set_node_markup(
        &mut self,
        pos: usize,
        ty: Option<NodeTypeId>,
        attrs: Option<&Attrs>,
        marks: Option<&[Mark]>,
    ) -> Result<()> {
        let node = self.doc().node_at(pos)?;
        let node = node.ok_or_else(|| Error::range("No node at given position"))?;
        let schema = node.schema();
        let ty = ty.unwrap_or(node.type_id());
        let marks = marks.unwrap_or(node.marks());
        let updated = schema.create(ty, attrs, Fragment::default(), marks)?;
        let end = pos + node.node_size();
        if node.is_leaf() {
            return self.replace_with(pos, end, updated);
        }
        if !schema.valid_content(ty, node.content()) {
            let name = &schema.node_type(ty).name;
            return Err(Error::range(format!(
                "Invalid content for node type {name}"
            )));
        }
        self.replace_markup(pos, end, updated)
    }

    pub fn split(
        &mut self,
        pos: usize,
        depth: usize,
        types_after: &[Option<NodeSpecifier>],
    ) -> Result<()> {
        let at = self.doc().resolve(pos)?;
        let (mut before, mut after) = (Fragment::default(), Fragment::default());
        for level in (0..depth).rev() {
            let node = at.node(at.depth() - depth + 1 + level);
            before = Fragment::from_node(node.copy(before));
            after = Fragment::from_node(match types_after.get(level) {
                Some(Some(specifier)) => specifier.create(node.schema(), after)?,
                _ => node.copy(after),
            });
        }
        self.step(Step::Replace(ReplaceStep {
            from: pos,
            to: pos,
            slice: Slice::new(before.append(&after), depth, depth),
            structure: true,
        }))
    }

    /// Joins the blocks around `pos`, `depth` levels deep.
    pub fn join(&mut self, pos: usize, depth: usize) -> Result<()> {
        let before = self.doc().resolve(pos - depth)?;
        let parent = before.parent();
        let inline_content = parent.ty().inline_content();
        let conversion = if inline_content {
            linebreak_conversion(parent.schema(), parent.type_id())
        } else {
            LinebreakConversion::None
        };
        let map_from = self.steps().len();
        if conversion == LinebreakConversion::ToNewlines {
            let after = self.doc().resolve(pos + depth)?;
            self.replace_linebreaks(after.parent(), after.before(after.depth())?, map_from)?;
        }
        if inline_content {
            self.clear_incompatible(
                pos + depth - 1,
                parent.type_id(),
                parent.content_match_at(before.parent_index()).id,
                conversion == LinebreakConversion::None,
            )?;
        }
        let start = self.map_since(map_from, pos - depth, 1);
        self.step(Step::Replace(ReplaceStep {
            from: start,
            to: self.map_since(map_from, pos + depth, -1),
            slice: Slice::default(),
            structure: true,
        }))?;
        if conversion == LinebreakConversion::ToNodes {
            let full = self.doc().resolve(start)?;
            let steps = self.steps().len();
            self.replace_newlines(full.parent(), full.before(full.depth())?, steps)?;
        }
        Ok(())
    }
}
