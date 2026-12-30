use super::{Error, Fragment, Node, ResolvedPos, Result, Slice};

/// The document around `from` with everything up to `to` replaced by the slice.
pub fn replace(from: &ResolvedPos, to: &ResolvedPos, slice: &Slice) -> Result<Node> {
    if slice.open_start > from.depth() {
        return Err(Error::replace(
            "Inserted content deeper than insertion position",
        ));
    }
    if from.depth() + slice.open_end != to.depth() + slice.open_start {
        return Err(Error::replace("Inconsistent open depths"));
    }
    replace_outer(from, to, slice, 0)
}

fn replace_outer(
    from: &ResolvedPos,
    to: &ResolvedPos,
    slice: &Slice,
    depth: usize,
) -> Result<Node> {
    let index = from.index(depth);
    let node = from.node(depth);
    if index == to.index(depth) && depth < from.depth() - slice.open_start {
        let inner = replace_outer(from, to, slice, depth + 1)?;
        return Ok(node.copy(node.content().replace_child(index, inner)));
    }
    if slice.content.size() == 0 {
        return close(node, replace_two_way(from, to, depth)?);
    }
    let flat = slice.open_start == 0 && slice.open_end == 0;
    if flat && from.depth() == depth && to.depth() == depth {
        let content = from.parent().content();
        let before = content.cut(0, from.parent_offset()).append(&slice.content);
        let after = content.cut(to.parent_offset(), content.size());
        return close(from.parent(), before.append(&after));
    }
    let (start, end) = prepare_slice(slice, from)?;
    close(node, replace_three_way(from, &start, &end, to, depth)?)
}

fn check_join(main: &Node, sub: &Node) -> Result<()> {
    if main
        .schema()
        .compatible_content(sub.type_id(), main.type_id())
    {
        return Ok(());
    }
    Err(Error::replace(format!(
        "Cannot join {} onto {}",
        sub.ty().name,
        main.ty().name
    )))
}

fn joinable<'a>(before: &'a ResolvedPos, after: &ResolvedPos, depth: usize) -> Result<&'a Node> {
    let node = before.node(depth);
    check_join(node, after.node(depth))?;
    Ok(node)
}

fn add_node(child: Node, target: &mut Vec<Node>) {
    match target.last_mut() {
        Some(last) => match last.join_text(&child) {
            Some(joined) => *last = joined,
            None => target.push(child),
        },
        None => target.push(child),
    }
}

/// Adds the children up to `end`.
fn add_before(end: &ResolvedPos, depth: usize, target: &mut Vec<Node>) {
    add_children(end.node(depth), 0, end.index(depth), target);
    add_cut_end(end, depth, target);
}

/// Adds the children from `start` on.
fn add_after(start: &ResolvedPos, depth: usize, target: &mut Vec<Node>) {
    let node = start.node(depth);
    let index = add_cut_start(start, depth, target);
    add_children(node, index, node.child_count(), target);
}

fn add_between(start: &ResolvedPos, end: &ResolvedPos, depth: usize, target: &mut Vec<Node>) {
    let index = add_cut_start(start, depth, target);
    add_children(end.node(depth), index, end.index(depth), target);
    add_cut_end(end, depth, target);
}

fn add_children(node: &Node, from: usize, to: usize, target: &mut Vec<Node>) {
    for index in from..to {
        add_node(node.child(index).clone(), target);
    }
}

/// Adds the rest of the text that a position is in, and returns the index of the next child.
fn add_cut_start(start: &ResolvedPos, depth: usize, target: &mut Vec<Node>) -> usize {
    let index = start.index(depth);
    if start.depth() > depth {
        return index + 1;
    }
    match start.node_after() {
        Some(rest) if start.text_offset() > 0 => {
            add_node(rest, target);
            index + 1
        }
        _ => index,
    }
}

fn add_cut_end(end: &ResolvedPos, depth: usize, target: &mut Vec<Node>) {
    if end.depth() > depth || end.text_offset() == 0 {
        return;
    }
    if let Some(text) = end.node_before() {
        add_node(text, target);
    }
}

fn close(node: &Node, content: Fragment) -> Result<Node> {
    if !node.schema().valid_content(node.type_id(), &content) {
        let name = &node.ty().name;
        return Err(Error::replace(format!("Invalid content for node {name}")));
    }
    Ok(node.copy(content))
}

fn replace_three_way(
    from: &ResolvedPos,
    start: &ResolvedPos,
    end: &ResolvedPos,
    to: &ResolvedPos,
    depth: usize,
) -> Result<Fragment> {
    let inner = depth + 1;
    let open_start = (from.depth() > depth)
        .then(|| joinable(from, start, inner))
        .transpose()?;
    let open_end = (to.depth() > depth)
        .then(|| joinable(end, to, inner))
        .transpose()?;
    let mut content = Vec::new();
    add_before(from, depth, &mut content);
    match (open_start, open_end) {
        (Some(open_start), Some(open_end)) if start.index(depth) == end.index(depth) => {
            check_join(open_start, open_end)?;
            let joined = replace_three_way(from, start, end, to, inner)?;
            add_node(close(open_start, joined)?, &mut content);
        }
        _ => {
            if let Some(open_start) = open_start {
                add_node(
                    close(open_start, replace_two_way(from, start, inner)?)?,
                    &mut content,
                );
            }
            add_between(start, end, depth, &mut content);
            if let Some(open_end) = open_end {
                add_node(
                    close(open_end, replace_two_way(end, to, inner)?)?,
                    &mut content,
                );
            }
        }
    }
    add_after(to, depth, &mut content);
    Ok(Fragment::new(content))
}

fn replace_two_way(from: &ResolvedPos, to: &ResolvedPos, depth: usize) -> Result<Fragment> {
    let mut content = Vec::new();
    add_before(from, depth, &mut content);
    if from.depth() > depth {
        let node = joinable(from, to, depth + 1)?;
        add_node(
            close(node, replace_two_way(from, to, depth + 1)?)?,
            &mut content,
        );
    }
    add_after(to, depth, &mut content);
    Ok(Fragment::new(content))
}

/// Wraps the slice in the ancestors it goes into, so that its ends resolve to the same depths.
fn prepare_slice(slice: &Slice, along: &ResolvedPos) -> Result<(ResolvedPos, ResolvedPos)> {
    let extra = along.depth() - slice.open_start;
    let mut node = along.node(extra).copy(slice.content.clone());
    for depth in (0..extra).rev() {
        node = along.node(depth).copy(Fragment::from_node(node));
    }
    let start = ResolvedPos::resolve(&node, slice.open_start + extra)?;
    let end = ResolvedPos::resolve(&node, node.content().size() - slice.open_end - extra)?;
    Ok((start, end))
}
