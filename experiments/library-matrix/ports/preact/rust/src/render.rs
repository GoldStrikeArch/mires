//! render.js

use std::rc::Rc;

use crate::context::ContextMap;
use crate::diff::{commit_root, diff, Commit};
use crate::dom::Dom;
use crate::options;
use crate::vnode::{Child, Done, Kind, VNode};

/// A container and the tree last rendered into it, which Preact keeps in a field of the container.
pub struct Root {
    container: Dom,
    tree: Option<Rc<VNode>>,
}

impl Root {
    pub const fn new(container: Dom) -> Self {
        Self {
            container,
            tree: None,
        }
    }

    pub fn render(&mut self, child: Child) -> Done {
        if let Some(hook) = options::get().root {
            hook(&child);
        }
        let new = VNode::new(Kind::Fragment([child].into()), None, None);
        let old = self.tree.replace(new.clone());
        let start = match &old {
            Some(old) => old.dom.get(),
            None => self.container.first_child(),
        };
        let mut commit = Commit::default();
        let namespace = self.container.namespace();
        diff(
            self.container,
            &new,
            old.as_ref(),
            &ContextMap::default(),
            namespace,
            &mut commit,
            start,
        )?;
        commit_root(commit, &new)
    }
}
