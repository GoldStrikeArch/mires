//! preact/hooks

use std::any::Any;
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::rc::{Rc, Weak};

use crate::component::{Component, Erased, RenderCallback};
use crate::context::{subscribe, Context};
use crate::options::{self, Flush};
use crate::vnode::{Cleanup, Done, Error, NodeRef, Text, VNode};

/// An entry of a dependency list.
#[derive(Clone, PartialEq)]
pub enum Dep {
    Number(i32),
    Bool(bool),
    Text(Text),
}

impl From<i32> for Dep {
    fn from(value: i32) -> Self {
        Self::Number(value)
    }
}

impl From<bool> for Dep {
    fn from(value: bool) -> Self {
        Self::Bool(value)
    }
}

impl From<&Text> for Dep {
    fn from(value: &Text) -> Self {
        Self::Text(value.clone())
    }
}

type Args = Box<[Dep]>;

#[derive(Default)]
pub struct Hooks {
    list: RefCell<Vec<Hook>>,
    pending_effects: RefCell<Vec<Rc<EffectState>>>,
}

#[derive(Clone)]
enum Hook {
    Reducer(Rc<dyn ReducerHook>),
    Effect(Rc<EffectState>),
    Memo(Rc<dyn Any>),
    Context(Rc<Cell<bool>>),
}

/// The renderer's view of a reducer hook, whatever its types.
trait ReducerHook {
    fn apply_next(&self);
    /// `None` without an update, otherwise whether the update changed the value.
    fn pending_change(&self) -> Option<bool>;
    fn as_any(self: Rc<Self>) -> Rc<dyn Any>;
}

type Effect = Box<dyn FnOnce() -> Result<Option<Cleanup>, Error>>;

pub struct EffectState {
    phase: RefCell<Phase>,
    effect: RefCell<Option<Effect>>,
    cleanup: RefCell<Option<Cleanup>>,
    args: RefCell<Option<Args>>,
    pending_args: RefCell<Option<Args>>,
}

enum Phase {
    Layout,
    Passive,
    /// A passive cleanup of an unmounted component reports its errors to a surviving one.
    Unmounted(Option<Rc<Component>>),
}

impl EffectState {
    fn new(phase: Phase) -> Self {
        Self {
            phase: RefCell::new(phase),
            effect: RefCell::default(),
            cleanup: RefCell::default(),
            args: RefCell::default(),
            pending_args: RefCell::default(),
        }
    }

    fn clean_up(&self) -> Done {
        self.cleanup.take().map_or(Ok(()), |cleanup| cleanup())
    }

    fn invoke(&self) -> Done {
        if let Some(effect) = self.effect.take() {
            self.cleanup.replace(effect()?);
        }
        Ok(())
    }
}

thread_local! {
    static CURRENT_INDEX: Cell<usize> = const { Cell::new(0) };
    static CURRENT_COMPONENT: RefCell<Option<Rc<Component>>> = const { RefCell::new(None) };
    static AFTER_PAINT_EFFECTS: RefCell<VecDeque<Rc<Component>>> = const { RefCell::new(VecDeque::new()) };
    static UNMOUNT_CLEANUPS: RefCell<VecDeque<Rc<EffectState>>> = const { RefCell::new(VecDeque::new()) };
}

/// Adds the hooks to the renderer's options.
pub fn install() {
    options::update(|options| {
        options.flush_effects = Some(|| flush_unmount_cleanups(false));
        options.render = Some(before_render);
        options.diffed = Some(after_diff);
        options.commit = Some(|_, components| components.iter().for_each(run_layout_effects));
        options.unmount = Some(before_unmount);
    });
}

fn run_all(effects: &[Rc<EffectState>]) -> Done {
    effects.iter().try_for_each(|effect| effect.clean_up())?;
    effects.iter().try_for_each(|effect| effect.invoke())
}

fn before_render(vnode: &Rc<VNode>) -> Done {
    let component = vnode.component();
    if let Some(component) = &component {
        let hooks = component.hooks.borrow().clone();
        if let Some(hooks) = hooks {
            let is_rerun = CURRENT_COMPONENT.with_borrow(|current| {
                current
                    .as_ref()
                    .is_some_and(|current| Rc::ptr_eq(current, component))
            });
            let pending = hooks.pending_effects.take();
            if is_rerun {
                component.render_callbacks.take();
            } else {
                run_all(&pending)?;
            }
            for hook in &*hooks.list.borrow() {
                match hook {
                    Hook::Reducer(reducer) => reducer.apply_next(),
                    Hook::Effect(effect) => drop(effect.pending_args.take()),
                    Hook::Memo(_) | Hook::Context(_) => {}
                }
            }
        }
    }
    // Set last: an effect flushed above can render another root.
    CURRENT_COMPONENT.replace(component);
    CURRENT_INDEX.set(0);
    Ok(())
}

fn after_diff(vnode: &Rc<VNode>) {
    if let Some(component) = vnode.component() {
        if let Some(hooks) = &*component.hooks.borrow() {
            if !hooks.pending_effects.borrow().is_empty() {
                let length = AFTER_PAINT_EFFECTS.with_borrow_mut(|queue| {
                    queue.push_back(component.clone());
                    queue.len()
                });
                after_paint(length);
            }
            for hook in &*hooks.list.borrow() {
                if let Hook::Effect(effect) = hook {
                    if let Some(args) = effect.pending_args.take() {
                        effect.args.replace(Some(args));
                    }
                }
            }
        }
    }
    CURRENT_COMPONENT.take();
}

fn run_layout_effects(component: &Rc<Component>) {
    let callbacks = component.render_callbacks.take();
    let (effects, calls): (Vec<_>, Vec<_>) = callbacks
        .into_iter()
        .partition(|callback| matches!(callback, RenderCallback::LayoutEffect(_)));
    let effects: Vec<_> = effects
        .into_iter()
        .filter_map(|callback| match callback {
            RenderCallback::LayoutEffect(effect) => Some(effect),
            RenderCallback::Call(_) => None,
        })
        .collect();
    let callbacks = match run_all(&effects) {
        Ok(()) => calls,
        // Only this component skips its other effects; `commit_root` reports to its boundary.
        Err(error) => vec![RenderCallback::Call(Box::new(move || Err(error)))],
    };
    component.render_callbacks.replace(callbacks);
}

/// The closest mounted component that errors of a deferred cleanup go to.
fn surviving_parent(vnode: &VNode) -> Option<Rc<Component>> {
    let mut parent = vnode.parent();
    while let Some(vnode) = parent {
        if let Some(component) = vnode
            .component()
            .filter(|component| component.parent_dom.get().is_some())
        {
            return Some(component);
        }
        parent = vnode.parent();
    }
    None
}

fn before_unmount(vnode: &Rc<VNode>) -> Done {
    let Some(component) = vnode.component() else {
        return Ok(());
    };
    let Some(hooks) = component.hooks.take() else {
        return Ok(());
    };
    let mut failure = None;
    for hook in &*hooks.list.borrow() {
        let Hook::Effect(effect) = hook else { continue };
        let is_passive = matches!(*effect.phase.borrow(), Phase::Passive);
        if is_passive && effect.cleanup.borrow().is_some() {
            effect
                .phase
                .replace(Phase::Unmounted(surviving_parent(vnode)));
            let length = UNMOUNT_CLEANUPS.with_borrow_mut(|cleanups| {
                cleanups.push_back(effect.clone());
                cleanups.len()
            });
            after_paint(length);
        } else if let Err(error) = effect.clean_up() {
            failure = Some(error);
        }
    }
    match failure {
        Some(error) => {
            let parent = component.vnode().and_then(|vnode| vnode.parent());
            (options::get().catch_error)(error, parent)
        }
        None => Ok(()),
    }
}

/// The paint flush reports errors to the surviving component above. The render queue keeps them for
/// that flush.
fn flush_unmount_cleanups(is_paint: bool) -> Done {
    let mut deferred = VecDeque::new();
    while let Some(effect) = UNMOUNT_CLEANUPS.with_borrow_mut(VecDeque::pop_front) {
        if let Err(error) = effect.clean_up() {
            if is_paint {
                let parent = match &*effect.phase.borrow() {
                    Phase::Unmounted(Some(component)) => component.vnode(),
                    _ => None,
                };
                (options::get().catch_error)(error, parent)?;
            } else {
                effect.cleanup.replace(Some(Box::new(move || Err(error))));
                deferred.push_back(effect);
            }
        }
    }
    UNMOUNT_CLEANUPS.replace(deferred);
    Ok(())
}

fn flush_after_paint_effects() -> Done {
    loop {
        flush_unmount_cleanups(true)?;
        while let Some(component) = AFTER_PAINT_EFFECTS.with_borrow_mut(VecDeque::pop_front) {
            let hooks = component.hooks.borrow().clone();
            let Some(hooks) = hooks.filter(|_| component.parent_dom.get().is_some()) else {
                continue;
            };
            let effects = hooks.pending_effects.borrow().clone();
            let result = run_all(&effects);
            hooks.pending_effects.take();
            if let Err(error) = result {
                let parent = component.vnode().and_then(|vnode| vnode.parent());
                (options::get().catch_error)(error, parent)?;
            }
        }
        if UNMOUNT_CLEANUPS.with_borrow(VecDeque::is_empty) {
            return Ok(());
        }
    }
}

fn after_paint(queue_length: usize) {
    if queue_length == 1 {
        let schedule: fn(Flush) = options::get()
            .request_animation_frame
            .expect("the driver schedules the effects");
        schedule(flush_after_paint_effects);
    }
}

fn wrong_order() -> ! {
    panic!("hooks are called in the same order")
}

fn current_component() -> Rc<Component> {
    CURRENT_COMPONENT
        .with_borrow(Clone::clone)
        .expect("hooks are called while rendering")
}

/// The next hook, or `None` in the first render, which adds it.
fn next_hook(component: &Component) -> Option<Hook> {
    let index = CURRENT_INDEX.replace(CURRENT_INDEX.get() + 1);
    component
        .hooks
        .borrow()
        .as_ref()?
        .list
        .borrow()
        .get(index)
        .cloned()
}

fn add_hook(component: &Component, hook: &Hook) {
    component
        .hooks
        .borrow_mut()
        .get_or_insert_default()
        .list
        .borrow_mut()
        .push(hook.clone());
}

fn args_changed(old: &RefCell<Option<Args>>, new: &[Dep]) -> bool {
    old.borrow().as_deref() != Some(new)
}

/// `shouldComponentUpdate` of a component with state hooks: batched updates can restore the
/// original value.
fn should_update(this: &Rc<Component>, next_props: &Erased, _next_state: &Erased) -> bool {
    let hooks = this.hooks.borrow();
    let Some(hooks) = &*hooks else {
        return true;
    };
    let mut updated_hook = false;
    let mut should_update = !Rc::ptr_eq(&this.props.borrow(), next_props);
    for hook in &*hooks.list.borrow() {
        if let Hook::Reducer(reducer) = hook {
            if let Some(is_new) = reducer.pending_change() {
                updated_hook = true;
                should_update |= is_new;
            }
        }
    }
    !updated_hook || should_update
}

pub type Dispatch<A> = Rc<dyn Fn(A)>;
type Reduce<S, A> = Rc<dyn Fn(&S, A) -> S>;

struct Reducer<S, A> {
    reduce: RefCell<Reduce<S, A>>,
    value: RefCell<S>,
    next_value: RefCell<Option<S>>,
    dispatch: Dispatch<A>,
}

impl<S: Clone + PartialEq + 'static, A: 'static> ReducerHook for Reducer<S, A> {
    fn apply_next(&self) {
        if let Some(next) = self.next_value.take() {
            self.value.replace(next);
        }
    }

    fn pending_change(&self) -> Option<bool> {
        self.next_value
            .borrow()
            .as_ref()
            .map(|next| *next != *self.value.borrow())
    }

    fn as_any(self: Rc<Self>) -> Rc<dyn Any> {
        self
    }
}

impl<S: Clone + PartialEq + 'static, A: 'static> Reducer<S, A> {
    fn create(component: &Rc<Component>, reduce: Reduce<S, A>, initial: S) -> Rc<Self> {
        let component = Rc::downgrade(component);
        Rc::new_cyclic(|this: &Weak<Self>| {
            let this = this.clone();
            Self {
                reduce: RefCell::new(reduce),
                value: RefCell::new(initial),
                next_value: RefCell::new(None),
                dispatch: Rc::new(move |action| {
                    if let (Some(this), Some(component)) = (this.upgrade(), component.upgrade()) {
                        this.dispatch(&component, action);
                    }
                }),
            }
        })
    }

    fn dispatch(&self, component: &Rc<Component>, action: A) {
        let current = self
            .next_value
            .borrow()
            .as_ref()
            .unwrap_or(&self.value.borrow())
            .clone();
        let reduce = self.reduce.borrow().clone();
        let next = reduce(&current, action);
        if current != next {
            self.next_value.replace(Some(next));
            component.set_state(Clone::clone, None);
        }
    }
}

pub fn use_reducer<S, A>(reduce: impl Fn(&S, A) -> S + 'static, initial: S) -> (S, Dispatch<A>)
where
    S: Clone + PartialEq + 'static,
    A: 'static,
{
    let component = current_component();
    let reduce: Reduce<S, A> = Rc::new(reduce);
    let reducer = match next_hook(&component) {
        Some(Hook::Reducer(reducer)) => {
            let reducer = reducer
                .as_any()
                .downcast::<Reducer<S, A>>()
                .unwrap_or_else(|_| wrong_order());
            reducer.reduce.replace(reduce);
            reducer
        }
        Some(_) => wrong_order(),
        None => {
            component.should_update.set(Some(should_update));
            let reducer = Reducer::create(&component, reduce, initial);
            add_hook(&component, &Hook::Reducer(reducer.clone()));
            reducer
        }
    };
    let value = reducer.value.borrow().clone();
    (value, reducer.dispatch.clone())
}

type Update<S> = Box<dyn FnOnce(&S) -> S>;

#[derive(Clone)]
pub struct SetState<S>(Dispatch<Update<S>>);

impl<S: 'static> SetState<S> {
    pub fn update(&self, change: impl FnOnce(&S) -> S + 'static) {
        (self.0)(Box::new(change));
    }
}

pub fn use_state<S: Clone + PartialEq + 'static>(initial: S) -> (S, SetState<S>) {
    let (value, dispatch) = use_reducer(|state, update: Update<S>| update(state), initial);
    (value, SetState(dispatch))
}

fn next_effect(component: &Component, phase: Phase) -> Rc<EffectState> {
    match next_hook(component) {
        Some(Hook::Effect(effect)) => effect,
        Some(_) => wrong_order(),
        None => {
            let effect = Rc::new(EffectState::new(phase));
            add_hook(component, &Hook::Effect(effect.clone()));
            effect
        }
    }
}

pub fn use_effect<const N: usize>(
    effect: impl FnOnce() -> Result<Option<Cleanup>, Error> + 'static,
    args: [Dep; N],
) {
    let component = current_component();
    let state = next_effect(&component, Phase::Passive);
    if args_changed(&state.args, &args) {
        state.effect.replace(Some(Box::new(effect)));
        state.pending_args.replace(Some(Box::new(args)));
        if let Some(hooks) = &*component.hooks.borrow() {
            hooks.pending_effects.borrow_mut().push(state);
        }
    }
}

pub fn use_layout_effect<const N: usize>(
    effect: impl FnOnce() -> Result<Option<Cleanup>, Error> + 'static,
    args: [Dep; N],
) {
    let component = current_component();
    let state = next_effect(&component, Phase::Layout);
    if args_changed(&state.args, &args) {
        state.effect.replace(Some(Box::new(effect)));
        state.pending_args.replace(Some(Box::new(args)));
        component
            .render_callbacks
            .borrow_mut()
            .push(RenderCallback::LayoutEffect(state));
    }
}

struct Memo<T>(RefCell<(Args, T)>);

pub fn use_memo<T: Clone + 'static, const N: usize>(
    factory: impl FnOnce() -> T,
    args: [Dep; N],
) -> T {
    let component = current_component();
    let memo = match next_hook(&component) {
        Some(Hook::Memo(memo)) => {
            Some(memo.downcast::<Memo<T>>().unwrap_or_else(|_| wrong_order()))
        }
        Some(_) => wrong_order(),
        None => None,
    };
    if let Some(memo) = &memo {
        let (known, value) = &*memo.0.borrow();
        if **known == args {
            return value.clone();
        }
    }
    let value = factory();
    let entry = (Args::from(args), value.clone());
    match memo {
        Some(memo) => drop(memo.0.replace(entry)),
        None => add_hook(&component, &Hook::Memo(Rc::new(Memo(RefCell::new(entry))))),
    }
    value
}

pub fn use_node_ref() -> NodeRef {
    use_memo(NodeRef::default, [])
}

pub fn use_context<T: Clone + PartialEq>(context: &'static Context<T>) -> T {
    let component = current_component();
    let provider = component.context.borrow().get(context.id).cloned();
    let subscribed = match next_hook(&component) {
        Some(Hook::Context(subscribed)) => subscribed,
        Some(_) => wrong_order(),
        None => {
            let subscribed = Rc::default();
            add_hook(&component, &Hook::Context(Rc::clone(&subscribed)));
            subscribed
        }
    };
    let Some(provider) = provider else {
        return context.default.clone();
    };
    if !subscribed.replace(true) {
        subscribe(&provider, &component);
    }
    context.value_of(&provider)
}
