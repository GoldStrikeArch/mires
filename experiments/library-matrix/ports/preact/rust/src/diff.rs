//! diff/index.js, and `getDomSibling`, which it shares with the render queue.

use std::rc::Rc;

use crate::children::diff_children;
use crate::component::{Component, Method, RenderCallback};
use crate::context::ContextMap;
use crate::dom::{Dom, Namespace};
use crate::options;
use crate::props::set_property;
use crate::vnode::{
    Attachment, Child, Done, Element, Error, Kind, Ref, Render, Text, VNode, Value,
};

/// What is left to do once the whole tree is in place.
#[derive(Default)]
pub struct Commit {
    components: Vec<Rc<Component>>,
    pub refs: Vec<RefUpdate>,
}

pub struct RefUpdate {
    pub reference: Ref,
    pub dom: Option<Dom>,
    pub owner: Rc<VNode>,
}

/// The first DOM node of the children from `start` on, or of what follows the component.
fn first_dom(vnode: &VNode, start: usize) -> Option<Dom> {
    let found = vnode
        .children
        .borrow()
        .iter()
        .skip(start)
        .flatten()
        .find_map(|child| child.dom.get());
    if found.is_some() || vnode.kind.is_dom() {
        return found;
    }
    dom_sibling(vnode)
}

pub fn dom_sibling(vnode: &VNode) -> Option<Dom> {
    let parent = vnode.parent()?;
    first_dom(&parent, vnode.index.get().map_or(0, |index| index + 1))
}

pub fn diff(
    parent_dom: Dom,
    new: &Rc<VNode>,
    old: Option<&Rc<VNode>>,
    context: &ContextMap,
    namespace: Namespace,
    commit: &mut Commit,
    old_dom: Option<Dom>,
) -> Result<Option<Dom>, Error> {
    if let Some(hook) = options::get().diff {
        hook(new);
    }
    let next = match &new.kind {
        Kind::Text(text) => {
            new.dom.set(Some(diff_text(old, text, parent_dom)));
            new.dom.get()
        }
        Kind::Element(element) => {
            let dom = diff_element(new, old, element, context, namespace, commit, parent_dom)?;
            new.dom.set(Some(dom));
            Some(dom)
        }
        Kind::Fragment(_) | Kind::Component { .. } => {
            let committed = commit.components.len();
            match diff_component(parent_dom, new, old, context, namespace, commit, old_dom) {
                Ok(next) => next,
                Err(error) => {
                    commit.components.truncate(committed);
                    recover(new, old);
                    (options::get().catch_error)(error, new.parent())?;
                    old_dom
                }
            }
        }
    };
    if let Some(hook) = options::get().diffed {
        hook(new);
    }
    Ok(next)
}

/// Leaves a vnode whose diff failed in a state from which a boundary can render again.
fn recover(new: &Rc<VNode>, old: Option<&Rc<VNode>>) {
    new.original.set(None);
    new.dom.set(old.and_then(|old| old.dom.get()));
    if new.children.borrow().is_empty() {
        new.children
            .replace(old.map(|old| old.children.take()).unwrap_or_default());
    }
    adopt_children(new);
    mark_as_force(new);
    if let Some(component) = old.and_then(|old| old.component()) {
        if !component
            .vnode()
            .is_some_and(|vnode| Rc::ptr_eq(&vnode, new))
        {
            component.vnode.replace(Rc::downgrade(new));
            new.component.replace(Some(component));
        }
    }
}

fn adopt_children(vnode: &Rc<VNode>) {
    for child in vnode.children.borrow().iter().flatten() {
        child.parent.replace(Rc::downgrade(vnode));
    }
}

fn mark_as_force(vnode: &VNode) {
    if let Some(component) = &*vnode.component.borrow() {
        component.force.set(true);
    }
    for child in vnode.children.borrow().iter().flatten() {
        mark_as_force(child);
    }
}

fn take_state_callbacks(component: &Component) {
    let callbacks = component.state_callbacks.take();
    component
        .render_callbacks
        .borrow_mut()
        .extend(callbacks.into_iter().map(|callback| {
            RenderCallback::Call(Box::new(move || {
                callback();
                Ok(())
            }))
        }));
}

fn enqueue_callbacks(component: &Rc<Component>, commit: &mut Commit) {
    if !component.render_callbacks.borrow().is_empty() {
        commit.components.push(component.clone());
    }
}

/// Whether the component keeps what it rendered last.
fn can_bail_out(component: &Rc<Component>, new: &VNode, old: &VNode) -> bool {
    if new.original.get() == old.original.get() && !component.dirty.get() {
        return true;
    }
    let Kind::Component { props, .. } = &new.kind else {
        return false;
    };
    !component.force.get()
        && component.should_update.get().is_some_and(|should_update| {
            !should_update(component, props, &component.next_state.borrow().clone())
        })
}

fn diff_component(
    parent_dom: Dom,
    new: &Rc<VNode>,
    old: Option<&Rc<VNode>>,
    context: &ContextMap,
    namespace: Namespace,
    commit: &mut Commit,
    old_dom: Option<Dom>,
) -> Result<Option<Dom>, Error> {
    let (definition, new_props) = new.kind.component();
    let mounted = old.and_then(|old| Some((old, old.component()?)));
    let component = match &mounted {
        Some((_, component)) => {
            if component.pending_error.get() {
                component.processing_exception.set(true);
            }
            component.clone()
        }
        None => Component::new(definition, &new_props, context),
    };
    new.component.replace(Some(component.clone()));
    component.vnode.replace(Rc::downgrade(new));

    if let Some((old, _)) = mounted {
        if can_bail_out(&component, new, old) {
            if new.original.get() != old.original.get() {
                component.props.replace(new_props);
                component
                    .state
                    .replace(component.next_state.borrow().clone());
                component.dirty.set(false);
            }
            new.dom.set(old.dom.get());
            new.children.replace(old.children.take());
            adopt_children(new);
            take_state_callbacks(&component);
            enqueue_callbacks(&component, commit);
            return Ok(dom_sibling(old));
        }
        if definition.has(Method::DidUpdate) {
            let (this, props, state) = (
                component.clone(),
                component.props.borrow().clone(),
                component.state.borrow().clone(),
            );
            let callback = RenderCallback::Call(Box::new(move || {
                definition.did_update(&this, &props, &state)
            }));
            component.render_callbacks.borrow_mut().push(callback);
        }
    } else if definition.has(Method::DidMount) {
        let this = component.clone();
        let callback = RenderCallback::Call(Box::new(move || definition.did_mount(&this)));
        component.render_callbacks.borrow_mut().push(callback);
    }

    component.context.replace(context.clone());
    component.props.replace(new_props);
    component.parent_dom.set(Some(parent_dom));
    component.force.set(false);

    let rendered = render(&component, new)?;
    if definition.is_class() {
        take_state_callbacks(&component);
    }
    component
        .state
        .replace(component.next_state.borrow().clone());

    let child_context = component.child_context.borrow().as_ref().map(|provided| {
        let mut merged = (**context).clone();
        merged.extend(
            provided
                .iter()
                .map(|(id, provider)| (*id, provider.clone())),
        );
        ContextMap::new(merged)
    });
    let context = child_context.as_ref().unwrap_or(context);
    let rendered = match &rendered {
        Child::Node(vnode) if vnode.key.is_none() => match &vnode.kind {
            Kind::Fragment(children) => children,
            _ => &rendered,
        },
        _ => &rendered,
    };
    let next = diff_children(
        parent_dom, rendered, new, old, context, namespace, commit, old_dom,
    )?;

    enqueue_callbacks(&component, commit);
    if component.processing_exception.get() {
        component.processing_exception.set(false);
        component.pending_error.set(false);
    }
    Ok(next)
}

/// Function components render again while they set state during render.
fn render(component: &Rc<Component>, vnode: &Rc<VNode>) -> Render {
    let mut remaining = if component.definition.is_class() {
        1
    } else {
        25
    };
    loop {
        component.dirty.set(false);
        if let Some(hook) = options::get().render {
            hook(vnode)?;
        }
        component
            .state
            .replace(component.next_state.borrow().clone());
        let rendered = match &vnode.kind {
            Kind::Fragment(children) => children.clone(),
            _ => component.definition.render(component)?,
        };
        remaining -= 1;
        if !component.dirty.get() || remaining == 0 {
            return Ok(rendered);
        }
    }
}

pub fn commit_root(commit: Commit, root: &Rc<VNode>) -> Done {
    for RefUpdate {
        reference,
        dom,
        owner,
    } in commit.refs
    {
        if let Err(error) = apply_ref(&reference, dom, None) {
            (options::get().catch_error)(error, owner.parent())?;
        }
    }
    if let Some(hook) = options::get().commit {
        hook(root, &commit.components);
    }
    for component in commit.components {
        for callback in component.render_callbacks.take() {
            let RenderCallback::Call(callback) = callback else {
                continue;
            };
            if let Err(error) = callback() {
                let parent = component.vnode().and_then(|vnode| vnode.parent());
                (options::get().catch_error)(error, parent)?;
                break;
            }
        }
    }
    Ok(())
}

fn diff_text(old: Option<&Rc<VNode>>, text: &Text, parent_dom: Dom) -> Dom {
    let known = old.and_then(|old| match &old.kind {
        Kind::Text(text) => Some((old.dom.get()?, text)),
        _ => None,
    });
    let Some((dom, old_text)) = known else {
        return parent_dom.create_text(text);
    };
    // Preact reads the falsy "" as "no old props", so an empty text is written again.
    if old_text != text || old_text.is_empty() {
        dom.set_data(text);
    }
    dom
}

fn find<'a>(props: &'a [(&'static str, Value)], name: &str) -> Option<&'a Value> {
    props
        .iter()
        .find(|(known, _)| *known == name)
        .map(|(_, value)| value)
}

fn diff_element(
    new: &Rc<VNode>,
    old: Option<&Rc<VNode>>,
    element: &Element,
    context: &ContextMap,
    namespace: Namespace,
    commit: &mut Commit,
    parent_dom: Dom,
) -> Result<Dom, Error> {
    let namespace = if element.tag == "svg" {
        Namespace::Svg
    } else {
        namespace
    };
    let dom = old
        .and_then(|old| old.dom.get())
        .unwrap_or_else(|| parent_dom.create_element(namespace, element.tag));
    let old_props = old.map_or(&[][..], |old| match &old.kind {
        Kind::Element(element) => &element.props[..],
        _ => &[],
    });

    for (name, value) in old_props {
        if find(&element.props, name).is_none() {
            set_property(dom, name, &Value::Null, Some(value), namespace);
        }
    }
    let mut input_value = None;
    let mut checked = None;
    for (name, value) in &element.props {
        match *name {
            "value" => input_value = Some(value),
            "checked" => checked = Some(value),
            _ => {
                let old_value = find(old_props, name);
                if !old_value.is_some_and(|old| old.is_same(value)) {
                    set_property(dom, name, value, old_value, namespace);
                }
            }
        }
    }

    let start = old.and_then(|old| first_dom(old, 0));
    diff_children(
        dom,
        &element.children,
        new,
        old,
        context,
        namespace,
        commit,
        start,
    )?;

    if let Some(value) =
        input_value.filter(|value| !matches!(value, Value::Null) && !dom.has_value(value))
    {
        set_property(dom, "value", value, find(old_props, "value"), namespace);
    }
    if let Some(value @ Value::Bool(checked)) = checked {
        if *checked != dom.is_checked() {
            set_property(dom, "checked", value, find(old_props, "checked"), namespace);
        }
    }
    Ok(dom)
}

/// Attaches a ref to `dom`, or detaches it from the element of its old `owner`.
pub fn apply_ref(reference: &Ref, dom: Option<Dom>, owner: Option<&VNode>) -> Done {
    match (reference, dom) {
        (Ref::Object(cell), dom) => cell.set(dom),
        (Ref::Callback(attach), Some(dom)) => {
            let attachment = attach(Some(dom)).map_or(Attachment::Plain, Attachment::WithCleanup);
            dom.state_or_default()
                .with_mut(|state| state.attachment = Some(attachment));
        }
        (Ref::Callback(attach), None) => {
            let state = owner.and_then(|owner| owner.dom.get()?.state());
            match state.and_then(|state| state.with_mut(|state| state.attachment.take())) {
                Some(Attachment::WithCleanup(cleanup)) => cleanup()?,
                Some(Attachment::Plain) => drop(attach(None)),
                None => {}
            }
        }
    }
    Ok(())
}

pub fn unmount(vnode: &Rc<VNode>, skip_remove: bool) -> Done {
    unmount_in(vnode, vnode, skip_remove)
}

/// `initiator` is the vnode whose unmounting removes `vnode`; its boundary gets the errors.
fn unmount_in(vnode: &Rc<VNode>, initiator: &Rc<VNode>, skip_remove: bool) -> Done {
    if let Some(hook) = options::get().unmount {
        hook(vnode)?;
    }
    let is_current =
        |cell: &crate::vnode::NodeRef| cell.get().is_none() || cell.get() == vnode.dom.get();
    match &vnode.reference {
        Some(Ref::Object(cell)) if !is_current(cell) => {}
        Some(reference) => {
            if let Err(error) = apply_ref(reference, None, Some(vnode)) {
                (options::get().catch_error)(error, initiator.parent())?;
            }
        }
        None => {}
    }
    if let Some(component) = &*vnode.component.borrow() {
        if let Some(will_unmount) = &*component.will_unmount.borrow() {
            if let Err(error) = will_unmount(component) {
                (options::get().catch_error)(error, initiator.parent())?;
            }
        }
        component.parent_dom.set(None);
        component.global_context.take();
        // A provider's own context refers back to it.
        component.child_context.take();
    }
    let skip_children = vnode.kind.is_dom() || skip_remove;
    for child in vnode.children.borrow().iter().flatten() {
        unmount_in(child, initiator, skip_children)?;
    }
    if !skip_remove {
        if let Some(dom) = vnode.dom.get().filter(|dom| dom.parent().is_some()) {
            dom.remove();
        }
    }
    vnode.dom.set(None);
    vnode.component.take();
    vnode.parent.take();
    Ok(())
}
