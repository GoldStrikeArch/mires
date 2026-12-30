//! create-element.js and the types of internal.d.ts.

use std::cell::{Cell, RefCell};
use std::ops::Deref;
use std::rc::{Rc, Weak};

use mires::JsValue;
use mires_web::Event;

use crate::component::{erase, Component, Definition, Erased, Function};
use crate::dom::Dom;
use crate::options;

/// The error a component or an effect fails with, and boundaries catch.
#[derive(Clone)]
pub struct Error(pub Rc<str>);

pub type Done = Result<(), Error>;
pub type Render = Result<Child, Error>;
pub type Cleanup = Box<dyn FnOnce() -> Done>;

/// A string shared between renders without copying it.
#[derive(Clone)]
pub enum Text {
    Static(&'static str),
    Shared(Rc<str>),
}

impl Deref for Text {
    type Target = str;

    fn deref(&self) -> &str {
        match self {
            Self::Static(text) => text,
            Self::Shared(text) => text,
        }
    }
}

impl PartialEq for Text {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl From<&'static str> for Text {
    fn from(text: &'static str) -> Self {
        Self::Static(text)
    }
}

impl From<String> for Text {
    fn from(text: String) -> Self {
        Self::Shared(text.into())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Key {
    Id(u32),
    Name(&'static str),
}

pub type Handler = Rc<dyn Fn(Event)>;
pub type Styles = Rc<[(&'static str, Option<Text>)]>;

#[derive(Clone)]
pub enum Value {
    Null,
    Text(Text),
    Number(i32),
    Bool(bool),
    Style(Styles),
    Handler(Handler),
}

impl Value {
    /// JavaScript's `===`.
    pub fn is_same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Null, Self::Null) => true,
            (Self::Text(a), Self::Text(b)) => a == b,
            (Self::Number(a), Self::Number(b)) => a == b,
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::Style(a), Self::Style(b)) => Rc::ptr_eq(a, b),
            (Self::Handler(a), Self::Handler(b)) => Rc::ptr_eq(a, b),
            _ => false,
        }
    }

    /// The host value of a primitive. Styles and handlers never reach the DOM as they are.
    pub fn to_js(&self) -> JsValue {
        match self {
            Self::Null | Self::Style(_) | Self::Handler(_) => JsValue::null(),
            Self::Text(text) => JsValue::erase::<&str>(text),
            Self::Number(number) => JsValue::erase(*number),
            Self::Bool(flag) => JsValue::erase(*flag),
        }
    }
}

pub type NodeRef = Rc<Cell<Option<Dom>>>;

#[derive(Clone)]
pub enum Ref {
    Object(NodeRef),
    Callback(Rc<dyn Fn(Option<Dom>) -> Option<Cleanup>>),
}

impl Ref {
    pub fn is_same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Object(a), Self::Object(b)) => Rc::ptr_eq(a, b),
            (Self::Callback(a), Self::Callback(b)) => Rc::ptr_eq(a, b),
            _ => false,
        }
    }
}

/// What a callback ref left on its element, until the ref is detached.
pub enum Attachment {
    Plain,
    WithCleanup(Cleanup),
}

pub enum Attribute {
    Key(Key),
    Ref(Ref),
    Prop(&'static str, Value),
}

pub fn prop(name: &'static str, value: impl Into<Value>) -> Attribute {
    Attribute::Prop(name, value.into())
}

pub fn class(name: &'static str) -> Attribute {
    prop("className", name)
}

pub fn on(name: &'static str, handler: impl Fn(Event) + 'static) -> Attribute {
    Attribute::Prop(name, Value::Handler(Rc::new(handler)))
}

macro_rules! into_value {
    ($($from:ty => $value:expr),* $(,)?) => {
        $(impl From<$from> for Value {
            fn from(value: $from) -> Self {
                $value(value)
            }
        })*
    };
}
into_value!(&'static str => |text| Self::Text(Text::Static(text)), Text => Self::Text, i32 => Self::Number, bool => Self::Bool);

impl<T: Into<Self>> From<Option<T>> for Value {
    fn from(value: Option<T>) -> Self {
        value.map_or(Self::Null, Into::into)
    }
}

#[derive(Clone, Default)]
pub enum Child {
    #[default]
    Empty,
    Text(Text),
    Node(Rc<VNode>),
    List(Rc<Vec<Child>>),
}

impl From<()> for Child {
    fn from((): ()) -> Self {
        Self::Empty
    }
}

impl<T: Into<Text>> From<T> for Child {
    fn from(text: T) -> Self {
        Self::Text(text.into())
    }
}

impl<const N: usize> From<[Self; N]> for Child {
    fn from(children: [Self; N]) -> Self {
        Vec::from(children).into()
    }
}

impl From<Vec<Self>> for Child {
    fn from(children: Vec<Self>) -> Self {
        Self::List(Rc::new(children))
    }
}

pub struct Element {
    pub tag: &'static str,
    pub props: Vec<(&'static str, Value)>,
    pub children: Child,
}

#[derive(Clone)]
pub enum Kind {
    Text(Text),
    Element(Rc<Element>),
    Fragment(Child),
    Component {
        definition: &'static dyn Definition,
        props: Erased,
    },
}

impl Kind {
    pub const fn is_dom(&self) -> bool {
        matches!(self, Self::Text(_) | Self::Element(_))
    }

    /// The definition and props to render with. A fragment is a component without either.
    pub fn component(&self) -> (&'static dyn Definition, Erased) {
        match self {
            Self::Component { definition, props } => (*definition, props.clone()),
            _ => (&FRAGMENT, erase(())),
        }
    }

    pub fn same_type(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Element(a), Self::Element(b)) => a.tag == b.tag,
            (Self::Component { definition: a, .. }, Self::Component { definition: b, .. }) => {
                std::ptr::addr_eq(*a, *b)
            }
            (Self::Text(_), Self::Text(_)) | (Self::Fragment(_), Self::Fragment(_)) => true,
            _ => false,
        }
    }
}

static FRAGMENT: Function<()> = Function(|&()| Ok(Child::Empty));

pub type Children = Vec<Option<Rc<VNode>>>;

pub struct VNode {
    pub kind: Kind,
    pub key: Option<Key>,
    pub reference: Option<Ref>,
    pub children: RefCell<Children>,
    pub parent: RefCell<Weak<VNode>>,
    pub depth: Cell<u32>,
    pub dom: Cell<Option<Dom>>,
    pub component: RefCell<Option<Rc<Component>>>,
    /// Vnodes with the same `original` are copies of one another. `None` after a failed diff.
    pub original: Cell<Option<u32>>,
    /// The position among the siblings; while they are being matched, that of the old vnode.
    pub index: Cell<Option<usize>>,
    /// To be inserted while patching the children.
    pub insert: Cell<bool>,
    /// Matched with a new vnode in the current diff.
    pub matched: Cell<bool>,
    /// A matched new vnode that may stay in place.
    pub lis_candidate: Cell<bool>,
}

thread_local! {
    static VNODE_ID: Cell<u32> = const { Cell::new(0) };
}

fn next_id() -> u32 {
    VNODE_ID.with(|id| {
        id.set(id.get() + 1);
        id.get()
    })
}

impl VNode {
    fn with_original(kind: Kind, key: Option<Key>, reference: Option<Ref>, original: u32) -> Self {
        Self {
            kind,
            key,
            reference,
            children: RefCell::default(),
            parent: RefCell::default(),
            depth: Cell::new(0),
            dom: Cell::new(None),
            component: RefCell::default(),
            original: Cell::new(Some(original)),
            index: Cell::new(None),
            insert: Cell::new(false),
            matched: Cell::new(false),
            lis_candidate: Cell::new(false),
        }
    }

    pub fn new(kind: Kind, key: Option<Key>, reference: Option<Ref>) -> Rc<Self> {
        let vnode = Rc::new(Self::with_original(kind, key, reference, next_id()));
        if let Some(hook) = options::get().vnode {
            hook(&vnode);
        }
        vnode
    }

    /// A copy for a vnode that is already in use, with its own DOM and component.
    pub fn duplicate(&self) -> Rc<Self> {
        let (key, reference) = (self.key, self.reference.clone());
        match self.original.get() {
            Some(original) => Rc::new(Self::with_original(
                self.kind.clone(),
                key,
                reference,
                original,
            )),
            None => Self::new(self.kind.clone(), key, reference),
        }
    }

    pub fn parent(&self) -> Option<Rc<Self>> {
        self.parent.borrow().upgrade()
    }

    pub fn component(&self) -> Option<Rc<Component>> {
        self.component.borrow().clone()
    }
}

/// `createElement` for DOM elements: splits the key and the ref from the props.
pub fn h<const N: usize>(
    tag: &'static str,
    attributes: [Attribute; N],
    children: impl Into<Child>,
) -> Child {
    let mut props = Vec::with_capacity(N);
    let mut key = None;
    let mut reference = None;
    for attribute in attributes {
        match attribute {
            Attribute::Key(value) => key = Some(value),
            Attribute::Ref(value) => reference = Some(value),
            Attribute::Prop(name, value) => props.push((name, value)),
        }
    }
    let children = children.into();
    Child::Node(VNode::new(
        Kind::Element(Rc::new(Element {
            tag,
            props,
            children,
        })),
        key,
        reference,
    ))
}

pub fn fragment(key: Option<Key>, children: impl Into<Child>) -> Child {
    Child::Node(VNode::new(Kind::Fragment(children.into()), key, None))
}
