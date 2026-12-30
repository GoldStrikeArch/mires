//! diff/children.js

use std::rc::Rc;

use crate::context::ContextMap;
use crate::diff::{apply_ref, diff, dom_sibling, unmount, Commit, RefUpdate};
use crate::dom::{Dom, Namespace};
use crate::options;
use crate::vnode::{Child, Children, Done, Error, Kind, VNode};

#[expect(
    clippy::too_many_arguments,
    reason = "the parameters of Preact's diffChildren"
)]
pub fn diff_children(
    parent_dom: Dom,
    rendered: &Child,
    new_parent: &Rc<VNode>,
    old_parent: Option<&Rc<VNode>>,
    context: &ContextMap,
    namespace: Namespace,
    commit: &mut Commit,
    old_dom: Option<Dom>,
) -> Result<Option<Dom>, Error> {
    let old_children = old_parent.map(|old| old.children.borrow());
    let old_children = old_children
        .as_ref()
        .map_or(&[][..], |children| children.as_slice());
    let single;
    let rendered = match rendered {
        Child::List(children) => children.as_slice(),
        child => {
            single = [child.clone()];
            &single
        }
    };

    let mut old_dom = construct_new_children(new_parent, rendered, old_children, old_dom)?;
    let mut first_dom = None;

    let new_children = new_parent.children.borrow();
    for (index, child) in new_children.iter().enumerate() {
        let Some(child) = child else { continue };
        let old = child
            .index
            .replace(Some(index))
            .and_then(|index| old_children[index].as_ref());
        let next = diff(parent_dom, child, old, context, namespace, commit, old_dom)?;
        let new_dom = child.dom.get();

        update_ref(child, old, new_dom, commit)?;
        first_dom = first_dom.or(new_dom);

        // A component that starts at `old_dom` is already in place, and its diff may have unmounted
        // that node.
        let is_component = !child.kind.is_dom();
        let in_place = is_component
            && child.original.get().is_some()
            && old_dom.is_some()
            && old_dom == old.and_then(|old| old.dom.get());
        if child.insert.get() && !in_place {
            let is_mounting = old.is_none_or(|old| old.original.get().is_none());
            old_dom = insert(child, old_dom, parent_dom, is_mounting);
        } else if is_component {
            old_dom = next;
        } else if let Some(dom) = new_dom {
            old_dom = dom.next_sibling();
        }

        // The old vnode's DOM is stale from here on, hide it from `dom_sibling`.
        if let Some(old) = old.filter(|old| old.parent.borrow().strong_count() > 0) {
            old.parent.take();
            old.dom.set(None);
        }
        child.insert.set(false);
        child.lis_candidate.set(false);
    }
    new_parent.dom.set(first_dom);
    Ok(old_dom)
}

fn update_ref(
    new: &Rc<VNode>,
    old: Option<&Rc<VNode>>,
    dom: Option<Dom>,
    commit: &mut Commit,
) -> Done {
    let old_ref = old.and_then(|old| old.reference.as_ref());
    let is_same = match (old_ref, &new.reference) {
        (Some(old), Some(new)) => old.is_same(new),
        (None, None) => true,
        _ => false,
    };
    if is_same {
        return Ok(());
    }
    if let Some(reference) = old_ref {
        if let Err(error) = apply_ref(reference, None, old.map(|old| &**old)) {
            (options::get().catch_error)(error, new.parent())?;
        }
    }
    if let Some(reference) = &new.reference {
        commit.refs.push(RefUpdate {
            reference: reference.clone(),
            dom,
            owner: new.clone(),
        });
    }
    Ok(())
}

fn to_vnode(child: &Child) -> Option<Rc<VNode>> {
    match child {
        Child::Empty => None,
        Child::Text(text) => Some(VNode::new(Kind::Text(text.clone()), None, None)),
        Child::List(_) => Some(VNode::new(Kind::Fragment(child.clone()), None, None)),
        Child::Node(vnode) if vnode.depth.get() > 0 => Some(vnode.duplicate()),
        Child::Node(vnode) => Some(vnode.clone()),
    }
}

fn construct_new_children(
    new_parent: &Rc<VNode>,
    rendered: &[Child],
    old_children: &[Option<Rc<VNode>>],
    mut old_dom: Option<Dom>,
) -> Result<Option<Dom>, Error> {
    let mut remaining = old_children.len();
    let mut skew = 0;
    let mut moved = false;
    let mut new_children = Children::with_capacity(rendered.len());

    for (index, child) in rendered.iter().enumerate() {
        let child = to_vnode(child);
        if let Some(child) = &child {
            let skewed_index = index as isize + skew;
            child.parent.replace(Rc::downgrade(new_parent));
            child.depth.set(new_parent.depth.get() + 1);

            let matching = find_matching_index(child, old_children, skewed_index, remaining);
            // Holds the index of the matching old child until `diff_children` has read it.
            child.index.set(matching);
            let old = matching.and_then(|index| old_children[index].as_ref());
            if matching.is_some() {
                remaining -= 1;
            }
            if let Some(old) = old {
                old.matched.set(true);
            }

            match matching {
                Some(matching) if old.is_some_and(|old| old.original.get().is_some()) => {
                    child.lis_candidate.set(true);
                    let distance = matching as isize - skewed_index;
                    // A neighbour recentres the next search; anything farther is a reorder.
                    if distance.abs() <= 1 {
                        skew += distance;
                    } else {
                        skew -= distance.signum();
                        moved = true;
                    }
                }
                _ => {
                    if matching.is_none() {
                        skew += old_children.len().cmp(&rendered.len()) as isize;
                    }
                    if child.kind.is_dom() {
                        child.insert.set(true);
                    }
                }
            }
        }
        new_children.push(child);
    }
    if moved {
        mark_moves(&new_children);
    }
    new_parent.children.replace(new_children);

    if remaining > 0 {
        for old in old_children
            .iter()
            .flatten()
            .filter(|old| !old.matched.get())
        {
            if old.dom.get() == old_dom {
                old_dom = dom_sibling(old);
            }
            unmount(old, false)?;
        }
    }
    Ok(old_dom)
}

/// Marks every matched child outside the longest increasing subsequence of old indices.
fn mark_moves(children: &[Option<Rc<VNode>>]) {
    let mut tails: Vec<Option<usize>> = Vec::new();
    let mut lis_lengths = vec![0; children.len()];
    for (child, length) in children.iter().zip(&mut lis_lengths) {
        if let Some(child) = child.as_ref().filter(|child| child.lis_candidate.get()) {
            let index = child.index.get();
            let position = tails.partition_point(|tail| *tail < index);
            if position == tails.len() {
                tails.push(index);
            } else {
                tails[position] = index;
            }
            *length = position + 1;
        }
    }
    let mut remaining = tails.len();
    for (child, length) in children.iter().zip(lis_lengths).rev() {
        if length > 0 && length == remaining {
            remaining -= 1;
        } else if let Some(child) = child.as_ref().filter(|_| length > 0) {
            child.insert.set(true);
        }
    }
}

fn is_match(old: Option<&Option<Rc<VNode>>>, child: &VNode) -> bool {
    matches!(old, Some(Some(old)) if !old.matched.get() && child.key == old.key && child.kind.same_type(&old.kind))
}

fn find_matching_index(
    child: &VNode,
    old_children: &[Option<Rc<VNode>>],
    skewed_index: isize,
    remaining: usize,
) -> Option<usize> {
    let at = |index: isize| {
        usize::try_from(index)
            .ok()
            .and_then(|index| old_children.get(index))
    };
    let candidate = at(skewed_index);
    if matches!(candidate, Some(None)) && child.key.is_none() || is_match(candidate, child) {
        return usize::try_from(skewed_index).ok();
    }
    let is_free = matches!(candidate, Some(Some(old)) if !old.matched.get());
    if remaining <= usize::from(is_free) {
        return None;
    }
    let before = (0..skewed_index).rev();
    let after = (skewed_index + 1).max(0)..old_children.len() as isize;
    before
        .chain(after)
        .find(|&index| is_match(at(index), child))
        .and_then(|index| usize::try_from(index).ok())
}

fn insert(
    vnode: &Rc<VNode>,
    mut old_dom: Option<Dom>,
    parent_dom: Dom,
    is_mounting: bool,
) -> Option<Dom> {
    if !vnode.kind.is_dom() {
        for child in vnode.children.borrow().iter().flatten() {
            child.parent.replace(Rc::downgrade(vnode));
            old_dom = insert(child, old_dom, parent_dom, false);
        }
        return old_dom;
    }

    let is_detached = |dom: &Dom| dom.parent().is_none();
    if old_dom.as_ref().is_some_and(is_detached) {
        old_dom = dom_sibling(vnode).filter(|dom| !is_detached(dom));
    }
    let mut next = old_dom;
    while let Some(comment) = next.filter(|next| next.is_comment()) {
        next = comment.next_sibling();
    }
    let dom = vnode.dom.get()?;
    if Some(dom) != next {
        if !is_mounting && parent_dom.can_move() && !is_detached(&dom) {
            parent_dom.move_before(dom, old_dom);
        } else {
            parent_dom.insert_before(dom, old_dom);
        }
    }

    let mut next = dom.next_sibling();
    while let Some(comment) =
        next.filter(|next| next.is_comment() && !next.data().starts_with("$s"))
    {
        next = comment.next_sibling();
    }
    next
}
