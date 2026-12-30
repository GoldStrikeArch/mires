//! create-context.js

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

use crate::component::{enqueue_render, erase, typed, Component, Definition, Erased};
use crate::vnode::{Child, Kind, Render, VNode};

/// The providers around a component, by the id of their context.
pub type ContextMap = Rc<HashMap<&'static str, Rc<Component>>>;

/// The components that read a context, in the order of their subscriptions.
#[derive(Default)]
pub struct Subscribers {
    next: Cell<u32>,
    components: RefCell<BTreeMap<u32, Rc<Component>>>,
}

pub struct Context<T: 'static> {
    pub id: &'static str,
    pub default: T,
}

struct ProviderProps<T> {
    value: T,
    children: Child,
}

impl<T: Clone + PartialEq> Context<T> {
    pub fn provider(&'static self, value: T, children: impl Into<Child>) -> Child {
        let props = erase(ProviderProps {
            value,
            children: children.into(),
        });
        Child::Node(VNode::new(
            Kind::Component {
                definition: self,
                props,
            },
            None,
            None,
        ))
    }

    /// The value of a provider found under this context's id.
    pub fn value_of(&self, provider: &Component) -> T {
        typed::<ProviderProps<T>>(&provider.props.borrow())
            .value
            .clone()
    }

    /// The provider's `shouldComponentUpdate`: a new value forces every subscriber.
    fn changed(this: &Rc<Component>, props: &Erased, _state: &Erased) -> bool {
        let is_new = typed::<ProviderProps<T>>(&this.props.borrow()).value
            != typed::<ProviderProps<T>>(props).value;
        if is_new {
            for component in this.subscribers.components.borrow().values() {
                component.force.set(true);
                enqueue_render(component);
            }
        }
        true
    }
}

impl<T: Clone + PartialEq> Definition for Context<T> {
    fn initial_state(&self, _props: &Erased) -> Erased {
        erase(())
    }

    fn render(&'static self, this: &Rc<Component>) -> Render {
        if this.child_context.borrow().is_none() {
            this.child_context
                .replace(Some(Rc::new(HashMap::from([(self.id, this.clone())]))));
            this.should_update.set(Some(Self::changed));
        }
        Ok(typed::<ProviderProps<T>>(&this.props.borrow())
            .children
            .clone())
    }
}

/// The provider's `sub`.
pub fn subscribe(provider: &Rc<Component>, component: &Rc<Component>) {
    let id = provider.subscribers.next.get();
    provider.subscribers.next.set(id + 1);
    provider
        .subscribers
        .components
        .borrow_mut()
        .insert(id, component.clone());

    let provider = provider.clone();
    let old = component.will_unmount.take();
    component.will_unmount.replace(Some(Box::new(move |this| {
        provider.subscribers.components.borrow_mut().remove(&id);
        old.as_ref().map_or(Ok(()), |old| old(this))
    })));
}
