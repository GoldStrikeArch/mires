//! options.js: the hooks through which `hooks` and the driver extend the renderer.

use std::cell::Cell;
use std::rc::Rc;

use mires_web::Event;

use crate::component::{catch_error, Component};
use crate::vnode::{Child, Done, Error, VNode};

pub type Flush = fn() -> Done;

#[derive(Clone, Copy)]
pub struct Options {
    pub vnode: Option<fn(&Rc<VNode>)>,
    pub root: Option<fn(&Child)>,
    pub diff: Option<fn(&Rc<VNode>)>,
    pub render: Option<fn(&Rc<VNode>) -> Done>,
    pub diffed: Option<fn(&Rc<VNode>)>,
    pub commit: Option<fn(&Rc<VNode>, &[Rc<Component>])>,
    pub unmount: Option<fn(&Rc<VNode>) -> Done>,
    pub flush_effects: Option<Flush>,
    pub event: Option<fn(Event) -> Event>,
    pub catch_error: fn(Error, Option<Rc<VNode>>) -> Done,
    pub debounce_rendering: Option<fn(Flush)>,
    pub request_animation_frame: Option<fn(Flush)>,
}

thread_local! {
    static OPTIONS: Cell<Options> = const {
        Cell::new(Options {
            vnode: None,
            root: None,
            diff: None,
            render: None,
            diffed: None,
            commit: None,
            unmount: None,
            flush_effects: None,
            event: None,
            catch_error,
            debounce_rendering: None,
            request_animation_frame: None,
        })
    };
}

pub fn get() -> Options {
    OPTIONS.with(Cell::get)
}

pub fn update(change: impl FnOnce(&mut Options)) {
    let mut options = get();
    change(&mut options);
    OPTIONS.with(|cell| cell.set(options));
}
