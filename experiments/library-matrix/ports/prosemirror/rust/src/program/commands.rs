use super::content::{level, order, Content};
use crate::model::{Fragment, Json, Node, Result, Slice};
use crate::transform::{
    can_join, can_split, drop_point, find_wrapping, join_point, lift_target, NodeSpecifier,
    ReplaceAroundStep, ReplaceStep, Step, Transform,
};

/// The random choices of one edit.
pub struct Choice {
    pub from: usize,
    pub to: usize,
    pub span: f64,
    pub far: f64,
    pub pick: u32,
}

/// Never splits a surrogate pair, like the selections an editor gets from the browser.
pub fn settle(doc: &Node, pos: usize) -> Result<usize> {
    let at = doc.resolve(pos)?;
    let offset = at.text_offset();
    if offset == 0 {
        return Ok(pos);
    }
    let text = at.parent().child(at.parent_index()).text();
    let splits = text.is_some_and(|text| text.splits_pair(offset));
    Ok(pos - usize::from(splits))
}

pub fn after(doc: &Node, from: usize, distance: f64) -> Result<usize> {
    settle(doc, doc.content().size().min(from + distance as usize))
}

pub fn anywhere(doc: &Node, at: f64) -> Result<usize> {
    settle(doc, (at * (doc.content().size() + 1) as f64) as usize)
}

/// What a text selection copies. It starts and ends in textblocks.
fn copy(doc: &Node, from: usize, to: usize, include_parents: bool) -> Result<Slice> {
    let inline = |pos| Ok(doc.resolve(pos)?.parent().ty().inline_content());
    if inline(from)? && inline(to)? {
        doc.slice(from, to, include_parents)
    } else {
        Ok(Slice::default())
    }
}

/// What the user does. A command edits the transform, or leaves it alone when it does not apply.
#[derive(Clone, Copy)]
pub enum Command {
    Type,
    Backspace,
    DeleteRange,
    ToggleMark,
    Split,
    Join,
    Wrap,
    Lift,
    SetBlockType,
    Paste,
    InsertNode,
    SetAttrs,
    NodeMark,
    Move,
    Raw,
}

impl Command {
    pub fn run(self, content: &mut Content, tr: &mut Transform, choice: &Choice) -> Result<()> {
        match self {
            Command::Type => type_text(content, tr, choice),
            Command::Backspace => tr.delete(choice.from, choice.to),
            Command::DeleteRange => {
                let to = after(tr.doc(), choice.to, choice.far * choice.far * 120.0)?;
                tr.delete_range(choice.from, to)
            }
            Command::ToggleMark => toggle_mark(content, tr, choice),
            Command::Split => split(content, tr, choice),
            Command::Join => join(tr, choice),
            Command::Wrap => wrap(content, tr, choice),
            Command::Lift => lift(content, tr, choice),
            Command::SetBlockType => {
                let types = &content.types;
                let (ty, attrs) = match choice.pick % 3 {
                    0 => (types.paragraph, None),
                    1 => (types.heading, Some(level(1 + choice.pick % 4))),
                    _ => (types.code_block, None),
                };
                tr.set_block_type(choice.from, choice.to, ty, attrs.as_ref())
            }
            Command::Paste => paste(tr, choice),
            Command::InsertNode => insert_node(content, tr, choice),
            Command::SetAttrs => set_attrs(content, tr, choice),
            Command::NodeMark => node_mark(content, tr, choice),
            Command::Move => move_slice(tr, choice),
            Command::Raw => raw(content, tr, choice),
        }
    }
}

fn type_text(content: &mut Content, tr: &mut Transform, choice: &Choice) -> Result<()> {
    let from = tr.doc().resolve(choice.from)?;
    let ty = from.parent().ty();
    let text = content.write(1 + choice.pick % 20, ty.spec.code);
    if ty.inline_content() {
        let to = if choice.pick % 4 != 0 {
            choice.from
        } else {
            choice.to
        };
        let text = content.schema.text(text, &from.marks())?;
        return tr.replace_with(choice.from, to, text);
    }
    let text = content.schema.text(text, &[])?;
    let paragraph = content
        .schema
        .node(content.types.paragraph, None, vec![text])?;
    tr.insert(choice.from, paragraph)
}

fn toggle_mark(content: &Content, tr: &mut Transform, choice: &Choice) -> Result<()> {
    let &Choice { from, to, pick, .. } = choice;
    let mark = match pick % 6 {
        0 => content.link(pick)?,
        1 => content.comment(pick)?,
        2 => content.mark("em", None)?,
        3 => content.mark("strong", None)?,
        4 => content.mark("code", None)?,
        _ => return tr.remove_marks(from, to, |_| true),
    };
    if !tr.doc().range_has_mark(from, to, &mark.ty) {
        tr.add_mark(from, to, &mark)
    } else if pick & 64 != 0 {
        tr.remove_mark_type(from, to, &mark.ty)
    } else {
        tr.remove_mark(from, to, &mark)
    }
}

fn split(content: &Content, tr: &mut Transform, choice: &Choice) -> Result<()> {
    let from = tr.doc().resolve(choice.from)?;
    let depth = 1 + choice.pick as usize % 2;
    let at_end = from.parent_offset() == from.parent().content().size();
    let paragraph = Some(NodeSpecifier::new(content.types.paragraph));
    let types_after = if !at_end || from.parent().type_id() != content.types.heading {
        Vec::new()
    } else if depth == 1 {
        vec![paragraph]
    } else {
        vec![None, paragraph]
    };
    if can_split(tr.doc(), choice.from, depth, &types_after)? {
        tr.split(choice.from, depth, &types_after)?;
    }
    Ok(())
}

fn join(tr: &mut Transform, choice: &Choice) -> Result<()> {
    if choice.pick % 3 != 0 {
        let dir = if choice.pick & 8 != 0 { 1 } else { -1 };
        return match join_point(tr.doc(), choice.from, dir)? {
            Some(point) => tr.join(point, 1),
            None => Ok(()),
        };
    }
    let from = tr.doc().resolve(choice.from)?;
    if from.depth() > 0 {
        let before = from.before(from.depth())?;
        if can_join(tr.doc(), before)? {
            tr.join(before, 1)?;
        }
    }
    Ok(())
}

fn wrap(content: &Content, tr: &mut Transform, choice: &Choice) -> Result<()> {
    let from = tr.doc().resolve(choice.from)?;
    let to = tr.doc().resolve(choice.to)?;
    let Some(range) = from.block_range(&to, None) else {
        return Ok(());
    };
    let types = &content.types;
    let (ty, attrs) = match choice.pick % 3 {
        0 => (types.blockquote, None),
        1 => (types.bullet_list, None),
        _ => (types.ordered_list, Some(order(1 + choice.pick % 9))),
    };
    match find_wrapping(&range, ty, attrs) {
        Some(wrapping) => tr.wrap(&range, &wrapping),
        None => Ok(()),
    }
}

fn lift(content: &Content, tr: &mut Transform, choice: &Choice) -> Result<()> {
    let from = tr.doc().resolve(choice.from)?;
    let to = tr.doc().resolve(choice.to)?;
    let in_list = |node: &Node| {
        let first = node.content().first_child();
        first.is_some_and(|first| first.type_id() == content.types.list_item)
    };
    let accept: Option<&dyn Fn(&Node) -> bool> = match choice.pick % 4 {
        0 => Some(&in_list),
        _ => None,
    };
    let Some(range) = from.block_range(&to, accept) else {
        return Ok(());
    };
    match lift_target(&range) {
        Some(target) => tr.lift(&range, target),
        None => Ok(()),
    }
}

fn paste(tr: &mut Transform, choice: &Choice) -> Result<()> {
    let start = anywhere(tr.doc(), choice.far)?;
    let end = after(tr.doc(), start, choice.span * 160.0)?;
    let slice = copy(tr.doc(), start, end, choice.pick % 8 == 0)?;
    if slice.size() == 0 {
        Ok(())
    } else if choice.pick & 16 != 0 {
        tr.replace(choice.from, choice.to, &slice)
    } else {
        tr.replace_range(choice.from, choice.to, &slice)
    }
}

fn insert_node(content: &mut Content, tr: &mut Transform, choice: &Choice) -> Result<()> {
    let node = match choice.pick % 4 {
        0 => content.leaf(content.types.horizontal_rule, None)?,
        1 => content.random_image()?,
        2 => {
            let ty = content.types.table;
            let table = content
                .schema
                .create_and_fill(ty, None, Fragment::default())?;
            table.expect("a table can be filled")
        }
        _ => {
            let text = content.write(5, false);
            let text = content.schema.text(text, &[])?;
            let ty = content.types.heading;
            content.schema.node(ty, Some(&level(2)), vec![text])?
        }
    };
    let to = if choice.pick & 16 != 0 {
        choice.to
    } else {
        choice.from
    };
    tr.replace_range_with(choice.from, to, node)
}

fn set_attrs(content: &Content, tr: &mut Transform, choice: &Choice) -> Result<()> {
    let from = tr.doc().resolve(choice.from)?;
    let types = &content.types;
    let value = 1 + choice.pick % 9;
    let found = (1..=from.depth()).rev().find(|&depth| {
        let ty = from.node(depth).type_id();
        ty == types.heading || ty == types.ordered_list
    });
    if let Some(depth) = found {
        let pos = from.before(depth)?;
        let (attr, plain) = if from.node(depth).type_id() == types.heading {
            ("level", types.paragraph)
        } else {
            ("order", types.bullet_list)
        };
        if choice.pick & 16 != 0 {
            tr.set_node_attribute(pos, attr, Json::Number(value as i32))
        } else {
            tr.set_node_markup(pos, Some(plain), None, None)
        }
    } else if from.depth() > 0 && choice.pick & 32 != 0 {
        let pos = from.before(from.depth())?;
        tr.set_node_markup(pos, Some(types.heading), Some(&level(value)), None)
    } else if choice.pick & 64 != 0 {
        tr.set_doc_attribute("version", Json::Number(value as i32))
    } else {
        tr.set_doc_attribute("version", Json::string(&format!("x{value}")))
    }
}

fn node_mark(content: &Content, tr: &mut Transform, choice: &Choice) -> Result<()> {
    let end = tr.doc().content().size().min(choice.from + 400);
    let mut found = None;
    tr.doc()
        .nodes_between(choice.from, end, &mut |node, pos, _| {
            if found.is_none() && pos >= choice.from && node.type_id() == content.types.image {
                found = Some((pos, node.marks().clone()));
            }
            found.is_none()
        });
    let Some((pos, marks)) = found else {
        return Ok(());
    };
    let mark = if choice.pick % 3 != 0 {
        content.comment(choice.pick)?
    } else {
        content.mark("em", None)?
    };
    if !mark.is_in_set(&marks) {
        tr.add_node_mark(pos, mark)
    } else if choice.pick & 64 != 0 {
        tr.remove_node_mark_type(pos, &mark.ty)
    } else {
        tr.remove_node_mark(pos, &mark)
    }
}

fn move_slice(tr: &mut Transform, choice: &Choice) -> Result<()> {
    let slice = copy(tr.doc(), choice.from, choice.to, false)?;
    let target = anywhere(tr.doc(), choice.far)?;
    if slice.size() == 0 {
        return Ok(());
    }
    let point = drop_point(tr.doc(), target, &slice)?.unwrap_or(target);
    tr.delete_range(choice.from, choice.to)?;
    let pos = tr.mapping().map(point, 1);
    match slice.content.nodes() {
        [node] if slice.open_start == 0 && slice.open_end == 0 => {
            tr.replace_range_with(pos, pos, node.clone())
        }
        _ => tr.replace_range(pos, pos, &slice),
    }
}

/// Steps that no command has checked, as a faulty or malicious peer would send them.
fn raw(content: &Content, tr: &mut Transform, choice: &Choice) -> Result<()> {
    let &Choice { from, to, pick, .. } = choice;
    let structure = pick & 16 != 0;
    match pick % 4 {
        0 => {
            let start = anywhere(tr.doc(), choice.far)?;
            let slice = tr
                .doc()
                .slice(start, after(tr.doc(), start, 30.0)?, false)?;
            tr.step(Step::Replace(ReplaceStep {
                from,
                to,
                slice,
                structure,
            }))
        }
        1 => {
            let end = after(tr.doc(), to, choice.far * 40.0)?;
            let blockquote = content.leaf(content.types.blockquote, None)?;
            tr.step(Step::ReplaceAround(ReplaceAroundStep {
                from,
                to: end,
                gap_from: from,
                gap_to: to,
                slice: Slice::closed(Fragment::from_node(blockquote)),
                insert: 1,
                structure,
            }))
        }
        2 => {
            let depth = tr.doc().resolve(from)?.depth();
            tr.split(from, depth.min(1 + (pick >> 4) as usize % 3), &[])
        }
        _ => {
            let heading = content.types.heading;
            let node = tr.doc().node_at(from)?;
            if node.is_none_or(|node| node.is_text() || node.type_id() == heading) {
                tr.set_node_attribute(from, "level", Json::string("x"))?;
            }
            Ok(())
        }
    }
}
