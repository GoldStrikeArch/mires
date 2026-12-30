//! Zod's memoizer: a recursive container parses each input object once per call, which is what
//! lets cyclic input end. A container that is not recursive takes its memo out on the first parse.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use mires::JsValue;

use crate::host;
use crate::issue::{Issue, Payload};
use crate::schema::{Def, DiscriminatedUnion, Schema};

/// What one `safeParse` call shares: Zod's `ctx`, and the memoizer's `handoff` and `open`.
pub struct Context {
    id: u32,
    buckets: HashMap<*const Schema, Rc<Bucket>>,
    back_edges: Option<JsValue>,
    handoff: Option<Rc<Bucket>>,
    open: Vec<(Rc<Bucket>, usize)>,
}

/// Results by input object. A `WeakMap` holds JavaScript values only, so it holds their indices.
struct Bucket {
    index: JsValue,
    entries: RefCell<Vec<Entry>>,
}

struct Entry {
    value: JsValue,
    /// `None` until the container is finished.
    issues: Option<Vec<Issue>>,
}

pub struct Memo {
    state: Cell<State>,
    last: RefCell<Option<(u32, Rc<Bucket>)>>,
    recursive: Cell<Option<bool>>,
}

#[derive(Clone, Copy, PartialEq)]
enum State {
    Unknown,
    Assumed,
    Recursive,
    Detached,
}

/// How sure the walk is that a schema contains itself; the surest answer of the parts wins.
#[derive(Clone, Copy, PartialEq, PartialOrd)]
enum Recursion {
    None,
    Assumed,
    Proven,
}

impl Memo {
    pub fn new() -> Self {
        Self {
            state: Cell::new(State::Unknown),
            last: RefCell::new(None),
            recursive: Cell::new(None),
        }
    }
}

impl Context {
    pub fn new() -> Self {
        thread_local!(static CALLS: Cell<u32> = const { Cell::new(0) });
        CALLS.set(CALLS.get().wrapping_add(1));
        Self {
            id: CALLS.get(),
            buckets: HashMap::new(),
            back_edges: None,
            handoff: None,
            open: Vec::new(),
        }
    }

    /// Registers the empty output of the container that is being parsed.
    pub fn alloc(&mut self, input: JsValue, empty: JsValue) -> JsValue {
        if let Some(bucket) = self.handoff.take() {
            let index = bucket.entries.borrow().len();
            bucket.entries.borrow_mut().push(Entry {
                value: empty,
                issues: None,
            });
            host::weak_set(bucket.index, input, index);
            self.open.push((bucket, index));
        }
        empty
    }

    /// Stops a transform that would read a container before it is finished.
    pub fn guard(&self, value: JsValue) {
        if let Some(edges) = self.back_edges {
            let cyclic = value.is_object() && host::weak_has(edges, value);
            assert!(
                !cyclic,
                "Cannot parse a reference cycle that closes through a transform"
            );
        }
    }
}

impl Schema {
    /// Parses with `base`, or answers from the memo.
    pub fn memoized(
        &self,
        mut payload: Payload,
        ctx: &mut Context,
        base: impl FnOnce(Payload, &mut Context) -> Payload,
    ) -> Payload {
        match self.memo.state.get() {
            State::Detached => return base(payload, ctx),
            State::Recursive => {}
            state => match self.recursion(&mut HashSet::new()) {
                Recursion::None => {
                    self.memo.state.set(State::Detached);
                    return base(payload, ctx);
                }
                Recursion::Assumed if state == State::Unknown => {
                    self.memo.state.set(State::Assumed)
                }
                _ => self.memo.state.set(State::Recursive),
            },
        }
        let input = payload.value;
        if !input.is_object() {
            return base(payload, ctx);
        }
        let bucket = self.bucket(ctx);
        if host::weak_has(bucket.index, input) {
            let entry = &bucket.entries.borrow()[host::weak_get(bucket.index, input)];
            payload.value = entry.value;
            match &entry.issues {
                Some(issues) => payload.issues.extend(issues.iter().cloned()),
                None => {
                    payload.memo = true;
                    host::weak_add(
                        *ctx.back_edges.get_or_insert_with(host::weak_set_of_objects),
                        entry.value,
                    );
                }
            }
            return payload;
        }
        ctx.handoff = Some(bucket);
        let depth = ctx.open.len();
        let result = base(payload, ctx);
        ctx.handoff = None;
        if ctx.open.len() > depth {
            if let Some((bucket, index)) = ctx.open.pop() {
                bucket.entries.borrow_mut()[index].issues = Some(result.issues.clone());
            }
        }
        result
    }

    fn bucket(&self, ctx: &mut Context) -> Rc<Bucket> {
        match &*self.memo.last.borrow() {
            Some((id, bucket)) if *id == ctx.id => return bucket.clone(),
            _ => {}
        }
        let make = || {
            Rc::new(Bucket {
                index: host::weak_map(),
                entries: RefCell::new(Vec::new()),
            })
        };
        let bucket = ctx
            .buckets
            .entry(std::ptr::from_ref(self))
            .or_insert_with(make)
            .clone();
        self.memo.last.replace(Some((ctx.id, bucket.clone())));
        bucket
    }

    /// Zod's `isRecursive`: whether the schema's parts lead back to it.
    fn recursion(&self, stack: &mut HashSet<*const Schema>) -> Recursion {
        match self.memo.recursive.get() {
            Some(true) => return Recursion::Proven,
            Some(false) => return Recursion::None,
            None => {}
        }
        if !stack.insert(std::ptr::from_ref(self)) {
            return Recursion::Proven;
        }
        let mut result = Recursion::None;
        let mut check = |part: &Schema| {
            if result != Recursion::Proven {
                let answer = part.recursion(stack);
                if answer > result {
                    result = answer;
                }
            }
        };
        match &self.def {
            Def::Object(object) => {
                object.shape.iter().for_each(|(_, field)| check(field));
                object.catchall.iter().for_each(|catchall| check(catchall));
            }
            Def::Tuple { items, rest } => items.iter().chain(rest).for_each(|item| check(item)),
            Def::Union(options) | Def::DiscriminatedUnion(DiscriminatedUnion { options, .. }) => {
                options.iter().for_each(|option| check(option));
            }
            Def::Record { key: a, value: b } | Def::Intersection(a, b) | Def::Pipe(a, b) => {
                check(a);
                check(b);
            }
            Def::Array(inner)
            | Def::Optional(inner)
            | Def::Nullable(inner)
            | Def::Default(inner, _)
            | Def::Catch(inner, _) => check(inner),
            Def::Lazy { .. } => match self.resolved() {
                Some(inner) => check(&inner),
                None => result = Recursion::Assumed,
            },
            _ => {}
        }
        stack.remove(&std::ptr::from_ref(self));
        if result != Recursion::Assumed {
            self.memo.recursive.set(Some(result == Recursion::Proven));
        }
        result
    }
}
