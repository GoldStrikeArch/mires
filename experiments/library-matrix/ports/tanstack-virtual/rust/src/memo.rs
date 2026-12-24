use std::cell::RefCell;
use std::rc::Rc;

/// `memo` of virtual-core: the result stays until one of the dependencies changes identity.
/// No borrow outlives a call, so a computation may come back to its own memo.
pub struct Memo<D, R> {
    deps: RefCell<Option<D>>,
    result: RefCell<R>,
}

impl<D: PartialEq, R: Clone> Memo<D, R> {
    pub const fn new(deps: Option<D>, result: R) -> Self {
        Self {
            deps: RefCell::new(deps),
            result: RefCell::new(result),
        }
    }

    /// Stores the dependencies; true when the result has to be computed again.
    pub fn changed(&self, next: D) -> bool {
        if self.deps.borrow().as_ref() == Some(&next) {
            return false;
        }
        self.set_deps(next);
        true
    }

    pub fn set_deps(&self, deps: D) {
        self.deps.replace(Some(deps));
    }

    pub fn deps(&self) -> Option<D>
    where
        D: Clone,
    {
        self.deps.borrow().clone()
    }

    pub fn result(&self) -> R {
        self.result.borrow().clone()
    }

    pub fn set_result(&self, result: R) {
        self.result.replace(result);
    }
}

/// A shared value that is compared by address, as JavaScript compares objects.
pub struct ById<T: ?Sized>(pub Rc<T>);

impl<T: ?Sized> PartialEq for ById<T> {
    fn eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
}
