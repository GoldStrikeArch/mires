//! component.js and diff/catch-error.js: components, state updates and the render queue.

use std::any::Any;
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::marker::PhantomData;
use std::rc::{Rc, Weak};

use crate::context::{ContextMap, Subscribers};
use crate::diff::{commit_root, diff, dom_sibling, Commit};
use crate::dom::Dom;
use crate::hooks::{EffectState, Hooks};
use crate::options;
use crate::vnode::{Child, Done, Error, Key, Kind, Render, VNode};

/// Props or state, whose type only the component's definition knows.
pub type Erased = Rc<Opaque>;

pub struct Opaque(Box<dyn Any>);

pub fn erase<T: 'static>(value: T) -> Erased {
    Rc::new(Opaque(Box::new(value)))
}

pub fn typed<T: 'static>(value: &Erased) -> &T {
    value
        .0
        .downcast_ref()
        .expect("a component keeps the types of its definition")
}

/// A component's constructor and prototype, erased. `has` tells whether a method is defined.
pub trait Definition {
    fn initial_state(&self, props: &Erased) -> Erased;
    fn render(&'static self, this: &Rc<Component>) -> Render;

    fn is_class(&self) -> bool {
        false
    }
    fn has(&self, _method: Method) -> bool {
        false
    }
    fn should_update(&self, _this: &Rc<Component>, _props: &Erased, _state: &Erased) -> bool {
        true
    }
    fn did_mount(&self, _this: &Rc<Component>) -> Done {
        Ok(())
    }
    fn did_update(&self, _this: &Rc<Component>, _props: &Erased, _state: &Erased) -> Done {
        Ok(())
    }
    fn will_unmount(&self, _this: &Rc<Component>) -> Done {
        Ok(())
    }
    fn state_from_error(&self, state: &Erased, _error: &Error) -> Erased {
        state.clone()
    }
    fn did_catch(&self, _this: &Rc<Component>, _error: &Error) -> Done {
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Method {
    ShouldUpdate,
    DidMount,
    DidUpdate,
    WillUnmount,
    StateFromError,
    DidCatch,
}

pub enum RenderCallback {
    Call(Box<dyn FnOnce() -> Done>),
    LayoutEffect(Rc<EffectState>),
}

pub type StateCallback = Box<dyn FnOnce()>;
pub type WillUnmount = Box<dyn Fn(&Rc<Component>) -> Done>;
pub type ShouldUpdate = fn(&Rc<Component>, &Erased, &Erased) -> bool;

pub struct Component {
    pub definition: &'static dyn Definition,
    pub props: RefCell<Erased>,
    pub state: RefCell<Erased>,
    pub next_state: RefCell<Erased>,
    pub context: RefCell<ContextMap>,
    pub global_context: RefCell<Option<ContextMap>>,
    pub vnode: RefCell<Weak<VNode>>,
    pub parent_dom: Cell<Option<Dom>>,
    pub processing_exception: Cell<bool>,
    pub pending_error: Cell<bool>,
    pub force: Cell<bool>,
    pub dirty: Cell<bool>,
    pub render_callbacks: RefCell<Vec<RenderCallback>>,
    pub state_callbacks: RefCell<Vec<StateCallback>>,
    pub hooks: RefCell<Option<Rc<Hooks>>>,
    /// Instance methods that contexts and hooks install or wrap.
    pub should_update: Cell<Option<ShouldUpdate>>,
    pub will_unmount: RefCell<Option<WillUnmount>>,
    pub child_context: RefCell<Option<ContextMap>>,
    pub subscribers: Subscribers,
}

impl Component {
    pub fn new(
        definition: &'static dyn Definition,
        props: &Erased,
        context: &ContextMap,
    ) -> Rc<Self> {
        let state = definition.initial_state(props);
        let should_update: Option<ShouldUpdate> = definition
            .has(Method::ShouldUpdate)
            .then_some(|this, props, state| this.definition.should_update(this, props, state));
        let will_unmount: Option<WillUnmount> = if definition.has(Method::WillUnmount) {
            Some(Box::new(|this| this.definition.will_unmount(this)))
        } else {
            None
        };
        Rc::new(Self {
            definition,
            props: RefCell::new(props.clone()),
            state: RefCell::new(state.clone()),
            next_state: RefCell::new(state),
            context: RefCell::new(context.clone()),
            global_context: RefCell::new(Some(context.clone())),
            vnode: RefCell::default(),
            parent_dom: Cell::new(None),
            processing_exception: Cell::new(false),
            pending_error: Cell::new(false),
            force: Cell::new(false),
            dirty: Cell::new(true),
            render_callbacks: RefCell::default(),
            state_callbacks: RefCell::default(),
            hooks: RefCell::default(),
            should_update: Cell::new(should_update),
            will_unmount: RefCell::new(will_unmount),
            child_context: RefCell::default(),
            subscribers: Subscribers::default(),
        })
    }

    pub fn vnode(&self) -> Option<Rc<VNode>> {
        self.vnode.borrow().upgrade()
    }

    pub fn set_state(
        self: &Rc<Self>,
        update: impl FnOnce(&Erased) -> Erased,
        callback: Option<StateCallback>,
    ) {
        let next = update(&self.next_state.borrow());
        self.next_state.replace(next);
        if self.vnode().is_some() {
            self.state_callbacks.borrow_mut().extend(callback);
            enqueue_render(self);
        }
    }

    pub fn force_update(self: &Rc<Self>, callback: impl FnOnce() + 'static) {
        if self.vnode().is_some() {
            self.force.set(true);
            let callback = RenderCallback::Call(Box::new(move || {
                callback();
                Ok(())
            }));
            self.render_callbacks.borrow_mut().push(callback);
            enqueue_render(self);
        }
    }

    fn depth(&self) -> u32 {
        self.vnode().map_or(0, |vnode| vnode.depth.get())
    }
}

thread_local! {
    static RERENDER_QUEUE: RefCell<VecDeque<Rc<Component>>> = const { RefCell::new(VecDeque::new()) };
    static RERENDER_COUNT: Cell<usize> = const { Cell::new(0) };
}

fn schedule() {
    let debounce = options::get()
        .debounce_rendering
        .expect("the driver schedules the renders");
    debounce(process);
}

pub fn enqueue_render(component: &Rc<Component>) {
    if !component.dirty.replace(true) {
        RERENDER_QUEUE.with_borrow_mut(|queue| queue.push_back(component.clone()));
        let count = RERENDER_COUNT.get();
        RERENDER_COUNT.set(count + 1);
        if count == 0 {
            schedule();
        }
    }
}

/// Flushes the queue in the order of depth, then of insertion.
fn process() -> Done {
    let result = flush_queue();
    let length = RERENDER_QUEUE.with_borrow(VecDeque::len);
    RERENDER_COUNT.set(length);
    if length > 0 {
        schedule();
    }
    result
}

fn flush_queue() -> Done {
    let mut length = 1;
    while RERENDER_QUEUE.with_borrow(|queue| !queue.is_empty()) {
        if let Some(flush_effects) = options::get().flush_effects {
            flush_effects()?;
        }
        let next = RERENDER_QUEUE.with_borrow_mut(|queue| {
            if queue.len() > length {
                // Drain into a contiguous buffer so the stable depth sort also handles wrapped queues.
                let mut sorted: Vec<_> = queue.drain(..).collect();
                sorted.sort_by_key(|component| component.depth());
                *queue = sorted.into();
            }
            let next = queue.pop_front();
            length = queue.len();
            next
        });
        if let Some(component) = next.filter(|component| component.dirty.get()) {
            if let (Some(vnode), Some(parent_dom)) = (component.vnode(), component.parent_dom.get())
            {
                render_component(&component, &vnode, parent_dom)?;
            }
        }
    }
    Ok(())
}

fn render_component(component: &Rc<Component>, old: &Rc<VNode>, parent_dom: Dom) -> Done {
    let old_dom = old.dom.get();
    let original = old.original.get();
    let new = old.duplicate();
    new.original.set(original.map(|original| original + 1));
    new.parent.replace(old.parent.borrow().clone());
    new.depth.set(old.depth.get());
    new.index.set(old.index.get());
    if let Some(hook) = options::get().vnode {
        hook(&new);
    }
    let context = component
        .global_context
        .borrow()
        .clone()
        .unwrap_or_default();
    let mut commit = Commit::default();
    let start = old_dom.or_else(|| dom_sibling(old));
    diff(
        parent_dom,
        &new,
        Some(old),
        &context,
        parent_dom.namespace(),
        &mut commit,
        start,
    )?;

    new.original.set(original);
    if let (Some(parent), Some(index)) = (new.parent(), new.index.get()) {
        parent.children.borrow_mut()[index] = Some(new.clone());
    }
    commit_root(commit, &new)?;
    old.parent.take();
    old.dom.set(None);
    if new.dom.get() != old_dom {
        update_parent_dom(&new);
    }
    Ok(())
}

/// The first DOM node of a component is also that of the components around it.
fn update_parent_dom(vnode: &VNode) {
    let mut parent = vnode.parent();
    while let Some(vnode) = parent.filter(|parent| parent.component.borrow().is_some()) {
        let first = vnode
            .children
            .borrow()
            .iter()
            .flatten()
            .find_map(|child| child.dom.get());
        vnode.dom.set(first);
        parent = vnode.parent();
    }
}

/// Offers the error to a boundary; true when one took it and is going to render again.
fn handle_error(component: &Rc<Component>, error: &Error) -> Result<bool, Error> {
    component.force.set(true);
    let definition = component.definition;
    let derives = definition.has(Method::StateFromError);
    let catches = definition.has(Method::DidCatch);
    if derives {
        component.set_state(|state| definition.state_from_error(state, error), None);
    }
    if catches {
        definition.did_catch(component, error)?;
    }
    Ok((derives || catches) && component.dirty.get())
}

pub fn catch_error(mut error: Error, mut parent: Option<Rc<VNode>>) -> Done {
    while let Some(vnode) = parent {
        let component = vnode.component();
        let current = component.as_ref().and_then(|component| component.vnode());
        match (component, &current) {
            (Some(component), Some(_)) if !component.processing_exception.get() => {
                match handle_error(&component, &error) {
                    Ok(true) => {
                        component.pending_error.set(true);
                        return Ok(());
                    }
                    Ok(false) => {}
                    Err(thrown) => error = thrown,
                }
            }
            _ => {}
        }
        parent = current.unwrap_or(vnode).parent();
    }
    RERENDER_COUNT.set(0);
    Err(error)
}

/// What a method of a class component gets as `this`.
pub struct This<P, S> {
    component: Rc<Component>,
    types: PhantomData<fn() -> (P, S)>,
}

impl<P, S> Clone for This<P, S> {
    fn clone(&self) -> Self {
        Self::new(&self.component)
    }
}

impl<P, S> This<P, S> {
    fn new(component: &Rc<Component>) -> Self {
        Self {
            component: component.clone(),
            types: PhantomData,
        }
    }
}

impl<P: 'static, S: 'static> This<P, S> {
    pub fn set_state(&self, update: impl FnOnce(&S) -> S) {
        self.component
            .set_state(|state| erase(update(typed(state))), None);
    }

    pub fn set_state_then(&self, update: impl FnOnce(&S) -> S, callback: impl FnOnce() + 'static) {
        self.component.set_state(
            |state| erase(update(typed(state))),
            Some(Box::new(callback)),
        );
    }

    pub fn force_update(&self, callback: impl FnOnce() + 'static) {
        self.component.force_update(callback);
    }
}

type Pair<'a, P, S> = (&'a P, &'a S);

/// A class component: the methods it defines.
pub struct Class<P: 'static, S: 'static> {
    pub initial_state: fn(&P) -> S,
    pub render: fn(&This<P, S>, &P, &S) -> Render,
    pub should_update: Option<fn(current: Pair<P, S>, next: Pair<P, S>) -> bool>,
    pub did_mount: Option<fn()>,
    pub did_update: Option<fn(old: Pair<P, S>, current: Pair<P, S>)>,
    pub will_unmount: Option<fn()>,
    pub state_from_error: Option<fn(&S, &Error) -> S>,
    pub did_catch: Option<fn(&Error)>,
}

impl<P: 'static, S: 'static> Class<P, S> {
    pub const fn new(
        initial_state: fn(&P) -> S,
        render: fn(&This<P, S>, &P, &S) -> Render,
    ) -> Self {
        Self {
            initial_state,
            render,
            should_update: None,
            did_mount: None,
            did_update: None,
            will_unmount: None,
            state_from_error: None,
            did_catch: None,
        }
    }
}

impl<P: 'static, S: 'static> Definition for Class<P, S> {
    fn initial_state(&self, props: &Erased) -> Erased {
        erase((self.initial_state)(typed(props)))
    }

    fn render(&'static self, this: &Rc<Component>) -> Render {
        (self.render)(
            &This::new(this),
            typed(&this.props.borrow()),
            typed(&this.state.borrow()),
        )
    }

    fn is_class(&self) -> bool {
        true
    }

    fn has(&self, method: Method) -> bool {
        match method {
            Method::ShouldUpdate => self.should_update.is_some(),
            Method::DidMount => self.did_mount.is_some(),
            Method::DidUpdate => self.did_update.is_some(),
            Method::WillUnmount => self.will_unmount.is_some(),
            Method::StateFromError => self.state_from_error.is_some(),
            Method::DidCatch => self.did_catch.is_some(),
        }
    }

    fn should_update(&self, this: &Rc<Component>, props: &Erased, state: &Erased) -> bool {
        let (this_props, this_state) = (this.props.borrow(), this.state.borrow());
        let current = (typed(&this_props), typed(&this_state));
        self.should_update
            .is_none_or(|method| method(current, (typed(props), typed(state))))
    }

    fn did_mount(&self, _this: &Rc<Component>) -> Done {
        self.did_mount.into_iter().for_each(|method| method());
        Ok(())
    }

    fn did_update(&self, this: &Rc<Component>, props: &Erased, state: &Erased) -> Done {
        if let Some(method) = self.did_update {
            method(
                (typed(props), typed(state)),
                (typed(&this.props.borrow()), typed(&this.state.borrow())),
            );
        }
        Ok(())
    }

    fn will_unmount(&self, _this: &Rc<Component>) -> Done {
        self.will_unmount.into_iter().for_each(|method| method());
        Ok(())
    }

    fn state_from_error(&self, state: &Erased, error: &Error) -> Erased {
        self.state_from_error.map_or_else(
            || state.clone(),
            |method| erase(method(typed(state), error)),
        )
    }

    fn did_catch(&self, _this: &Rc<Component>, error: &Error) -> Done {
        self.did_catch.into_iter().for_each(|method| method(error));
        Ok(())
    }
}

/// A function component.
pub struct Function<P: 'static>(pub fn(&P) -> Render);

impl<P: 'static> Definition for Function<P> {
    fn initial_state(&self, _props: &Erased) -> Erased {
        erase(())
    }

    fn render(&'static self, this: &Rc<Component>) -> Render {
        (self.0)(typed(&this.props.borrow()))
    }
}

/// `createElement` for components.
pub trait Create<P: 'static>: Definition + Sized {
    fn keyed(&'static self, key: impl Into<Option<Key>>, props: P) -> Child {
        Child::Node(VNode::new(
            Kind::Component {
                definition: self,
                props: erase(props),
            },
            key.into(),
            None,
        ))
    }

    fn with(&'static self, props: P) -> Child {
        self.keyed(None, props)
    }
}

impl<P: 'static, S: 'static> Create<P> for Class<P, S> {}
impl<P: 'static> Create<P> for Function<P> {}
