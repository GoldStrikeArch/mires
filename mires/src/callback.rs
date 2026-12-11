//! Boundary-marshaled JavaScript callback handle (`JsCallback<Args, Ret>`).
//!
//! Unlike [`JsFn`](crate::JsFn) — which is zero-copy and restricted to [`HostValue`](crate::HostValue)
//! arguments and returns — [`JsCallback`] accepts arbitrary Rust types (`String`, `Vec<T>`, user
//! structs/enums, `Option<T>`, primitives, opaque handles, `()`, etc.) across `#[js_export]`
//! boundaries via [`marshal_to_js`](crate::marshal_to_js) and
//! [`marshal_from_js_unchecked`](crate::marshal_from_js_unchecked).

#[cfg(not(mires))]
use alloc::rc::Rc;
#[cfg(not(mires))]
use core::cell::RefCell;
use core::fmt;
#[cfg(mires)]
use core::marker::PhantomData;

use crate::JsValue;
#[cfg(mires)]
use crate::{invoke, marshal_from_js_unchecked, marshal_to_js, try_host, HostHandle, JsFn};

mod sealed {
    pub trait SealedCallbackArgs {}
}

/// Argument tuples (`()` through 4-tuples) supported by [`JsCallback::call`].
pub trait JsCallbackArgs: sealed::SealedCallbackArgs {
    #[cfg(mires)]
    #[doc(hidden)]
    fn invoke_marshaled(&self, func: JsValue) -> JsValue;
}

macro_rules! impl_js_callback_args {
    ($($idx:tt: $ty:ident),* $(,)?) => {
        impl<$($ty),*> sealed::SealedCallbackArgs for ($($ty,)*) {}

        impl<$($ty),*> JsCallbackArgs for ($($ty,)*) {
            #[cfg(mires)]
            fn invoke_marshaled(&self, func: JsValue) -> JsValue {
                invoke(func, JsValue::undefined(), &[$(marshal_to_js(&self.$idx)),*])
            }
        }
    };
}

impl_js_callback_args!();
impl_js_callback_args!(0: A0);
impl_js_callback_args!(0: A0, 1: A1);
impl_js_callback_args!(0: A0, 1: A1, 2: A2);
impl_js_callback_args!(0: A0, 1: A1, 2: A2, 3: A3);

/// Converts a shared Rust closure (`Fn`) taking 0 to 4 arbitrary Rust arguments into a
/// [`JsCallback`].
pub trait IntoMarshaledCallback<Args, Ret>: 'static {
    #[doc(hidden)]
    fn into_marshaled_callback(self) -> JsCallback<Args, Ret>;
}

/// Converts a mutable Rust closure (`FnMut`) taking 0 to 4 arbitrary Rust arguments into a
/// [`JsCallback`].
pub trait IntoMarshaledMutCallback<Args, Ret>: 'static {
    #[doc(hidden)]
    fn into_marshaled_mut_callback(self) -> JsCallback<Args, Ret>;
}

/// Converts a one-shot Rust closure (`FnOnce`) taking 0 to 4 arbitrary Rust arguments into a
/// [`JsCallback`].
pub trait IntoMarshaledOnceCallback<Args, Ret>: 'static {
    #[doc(hidden)]
    fn into_marshaled_once_callback(self) -> JsCallback<Args, Ret>;
}

/// A boundary-marshaled JavaScript function handle taking argument tuple `Args` and returning
/// `Ret`.
///
/// On `cfg(mires)`, this is a transparent [`HostHandle`](crate::HostHandle) with zero wrapper
/// overhead at `#[js_export]` boundaries; arguments and returns are marshaled automatically when
/// invoked. In generated `.d.mts` declarations, `JsCallback<(String,), bool>` emits
/// `(arg0: string) => boolean` and `JsCallback<(), ()>` emits `() => void`.
///
/// On native host targets (`cfg(not(mires))`), `JsCallback` wraps an `Rc<dyn Fn(Args) -> Ret>` so
/// exported Rust APIs and React components can be constructed and unit-tested natively under
/// `cargo test`.
#[cfg(mires)]
#[repr(transparent)]
pub struct JsCallback<Args, Ret = ()> {
    handle: HostHandle,
    _marker: PhantomData<fn(Args) -> Ret>,
}

/// A boundary-marshaled JavaScript function handle taking argument tuple `Args` and returning
/// `Ret`.
#[cfg(not(mires))]
pub struct JsCallback<Args, Ret = ()> {
    func: Rc<dyn Fn(Args) -> Ret>,
}

impl<Args, Ret> Clone for JsCallback<Args, Ret> {
    fn clone(&self) -> Self {
        #[cfg(mires)]
        {
            Self {
                handle: self.handle,
                _marker: PhantomData,
            }
        }
        #[cfg(not(mires))]
        {
            Self {
                func: Rc::clone(&self.func),
            }
        }
    }
}

impl<Args, Ret> fmt::Debug for JsCallback<Args, Ret> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("JsCallback")
    }
}

impl<Args, Ret> JsCallback<Args, Ret> {
    /// Creates a marshaled JavaScript callback from a shared Rust closure (`Fn`) taking 0 to 4
    /// arbitrary Rust arguments.
    #[must_use]
    pub fn new<F>(f: F) -> Self
    where
        F: IntoMarshaledCallback<Args, Ret>,
    {
        f.into_marshaled_callback()
    }

    /// Creates a marshaled JavaScript callback from a mutable Rust closure (`FnMut`) taking 0 to 4
    /// arbitrary Rust arguments.
    #[must_use]
    pub fn new_mut<F>(f: F) -> Self
    where
        F: IntoMarshaledMutCallback<Args, Ret>,
    {
        f.into_marshaled_mut_callback()
    }

    /// Creates a one-shot marshaled JavaScript callback from a `FnOnce` closure taking 0 to 4
    /// arbitrary Rust arguments.
    #[must_use]
    pub fn new_once<F>(f: F) -> Self
    where
        F: IntoMarshaledOnceCallback<Args, Ret>,
    {
        f.into_marshaled_once_callback()
    }

    /// Erases this callback handle to a [`JsValue`].
    ///
    /// # Panics
    ///
    /// Panics when called on a non-`mires` native host target.
    #[must_use]
    pub fn as_value(&self) -> JsValue {
        #[cfg(mires)]
        {
            self.handle.as_value()
        }
        #[cfg(not(mires))]
        {
            panic!("mires::JsCallback::as_value is only available on the mires JS target")
        }
    }

    /// Consumes this callback handle and returns it as a [`JsValue`].
    ///
    /// # Panics
    ///
    /// Panics when called on a non-`mires` native host target.
    #[must_use]
    pub fn into_value(self) -> JsValue {
        self.as_value()
    }

    /// Wraps a [`JsValue`] as a typed [`JsCallback`] if `typeof value === "function"`.
    #[must_use]
    pub fn from_value(value: JsValue) -> Option<Self> {
        #[cfg(mires)]
        {
            if value.is_function() {
                Some(Self::from_value_unchecked(value))
            } else {
                None
            }
        }
        #[cfg(not(mires))]
        {
            let _ = value;
            None
        }
    }

    /// Wraps a [`JsValue`] as a typed [`JsCallback`] without checking `typeof value === "function"`.
    ///
    /// # Panics
    ///
    /// Panics when called on a non-`mires` native host target.
    #[must_use]
    pub fn from_value_unchecked(value: JsValue) -> Self {
        #[cfg(mires)]
        {
            Self {
                handle: HostHandle::from_value(value),
                _marker: PhantomData,
            }
        }
        #[cfg(not(mires))]
        {
            let _ = value;
            panic!(
                "mires::JsCallback::from_value_unchecked is only available on the mires JS target"
            )
        }
    }

    /// Invokes this callback with argument tuple `args` and returns the marshaled result.
    pub fn call(&self, args: Args) -> Ret
    where
        Args: JsCallbackArgs,
    {
        #[cfg(mires)]
        {
            let raw = args.invoke_marshaled(self.handle.as_value());
            marshal_from_js_unchecked(raw)
        }
        #[cfg(not(mires))]
        {
            (self.func)(args)
        }
    }

    /// Invokes this callback inside a `try`/`catch` boundary, returning any thrown JavaScript
    /// exception as `Err(JsValue)`.
    ///
    /// # Errors
    ///
    /// Returns the thrown JavaScript exception value when the underlying function throws.
    pub fn try_call(&self, args: Args) -> Result<Ret, JsValue>
    where
        Args: JsCallbackArgs,
    {
        #[cfg(mires)]
        {
            let raw = try_host(|| args.invoke_marshaled(self.handle.as_value()))?;
            Ok(marshal_from_js_unchecked(raw))
        }
        #[cfg(not(mires))]
        {
            Ok((self.func)(args))
        }
    }
}

impl<Ret> JsCallback<(), Ret> {
    /// Invokes a 0-argument callback.
    pub fn call0(&self) -> Ret {
        self.call(())
    }
}

impl<A0, Ret> JsCallback<(A0,), Ret> {
    /// Invokes a 1-argument callback.
    pub fn call1(&self, a0: A0) -> Ret {
        self.call((a0,))
    }
}

impl<A0, A1, Ret> JsCallback<(A0, A1), Ret> {
    /// Invokes a 2-argument callback.
    pub fn call2(&self, a0: A0, a1: A1) -> Ret {
        self.call((a0, a1))
    }
}

impl<A0, A1, A2, Ret> JsCallback<(A0, A1, A2), Ret> {
    /// Invokes a 3-argument callback.
    pub fn call3(&self, a0: A0, a1: A1, a2: A2) -> Ret {
        self.call((a0, a1, a2))
    }
}

impl<A0, A1, A2, A3, Ret> JsCallback<(A0, A1, A2, A3), Ret> {
    /// Invokes a 4-argument callback.
    pub fn call4(&self, a0: A0, a1: A1, a2: A2, a3: A3) -> Ret {
        self.call((a0, a1, a2, a3))
    }
}

impl<Args, Ret> From<JsCallback<Args, Ret>> for JsValue {
    fn from(cb: JsCallback<Args, Ret>) -> Self {
        cb.into_value()
    }
}

#[cfg(mires)]
impl<Args, Ret> From<JsFn<Args, Ret>> for JsCallback<Args, Ret> {
    fn from(func: JsFn<Args, Ret>) -> Self {
        Self::from_value_unchecked(func.as_value())
    }
}

macro_rules! impl_marshaled_callback_arity {
    ($($arg:ident : $ty:ident),* $(,)?) => {
        impl<F, Ret $(, $ty)*> IntoMarshaledCallback<($($ty,)*), Ret> for F
        where
            F: Fn($($ty),*) -> Ret + 'static,
            Ret: 'static,
            $($ty: 'static,)*
        {
            fn into_marshaled_callback(self) -> JsCallback<($($ty,)*), Ret> {
                #[cfg(mires)]
                {
                    let js_fn = JsFn::new(move |$($arg: JsValue),*| -> JsValue {
                        let ret = self($(marshal_from_js_unchecked::<$ty>($arg)),*);
                        marshal_to_js(&ret)
                    });
                    JsCallback::from_value_unchecked(js_fn.as_value())
                }
                #[cfg(not(mires))]
                {
                    JsCallback {
                        func: Rc::new(move |($($arg,)*)| self($($arg),*)),
                    }
                }
            }
        }

        impl<F, Ret $(, $ty)*> IntoMarshaledMutCallback<($($ty,)*), Ret> for F
        where
            F: FnMut($($ty),*) -> Ret + 'static,
            Ret: 'static,
            $($ty: 'static,)*
        {
            fn into_marshaled_mut_callback(self) -> JsCallback<($($ty,)*), Ret> {
                #[cfg(mires)]
                {
                    let mut f = self;
                    let js_fn = JsFn::new_mut(move |$($arg: JsValue),*| -> JsValue {
                        let ret = f($(marshal_from_js_unchecked::<$ty>($arg)),*);
                        marshal_to_js(&ret)
                    });
                    JsCallback::from_value_unchecked(js_fn.as_value())
                }
                #[cfg(not(mires))]
                {
                    let cell = RefCell::new(self);
                    JsCallback {
                        func: Rc::new(move |($($arg,)*)| (cell.borrow_mut())($($arg),*)),
                    }
                }
            }
        }

        impl<F, Ret $(, $ty)*> IntoMarshaledOnceCallback<($($ty,)*), Ret> for F
        where
            F: FnOnce($($ty),*) -> Ret + 'static,
            Ret: 'static,
            $($ty: 'static,)*
        {
            fn into_marshaled_once_callback(self) -> JsCallback<($($ty,)*), Ret> {
                #[cfg(mires)]
                {
                    let js_fn = JsFn::new_once(move |$($arg: JsValue),*| -> JsValue {
                        let ret = self($(marshal_from_js_unchecked::<$ty>($arg)),*);
                        marshal_to_js(&ret)
                    });
                    JsCallback::from_value_unchecked(js_fn.as_value())
                }
                #[cfg(not(mires))]
                {
                    let cell = RefCell::new(Some(self));
                    JsCallback {
                        func: Rc::new(move |($($arg,)*)| {
                            let f = cell
                                .borrow_mut()
                                .take()
                                .expect("JsCallback::new_once invoked more than once");
                            f($($arg),*)
                        }),
                    }
                }
            }
        }
    };
}

impl_marshaled_callback_arity!();
impl_marshaled_callback_arity!(a0: A0);
impl_marshaled_callback_arity!(a0: A0, a1: A1);
impl_marshaled_callback_arity!(a0: A0, a1: A1, a2: A2);
impl_marshaled_callback_arity!(a0: A0, a1: A1, a2: A2, a3: A3);

#[cfg(all(test, not(mires)))]
mod tests {
    use alloc::format;
    use alloc::rc::Rc;
    use alloc::string::String;
    use alloc::vec;
    use alloc::vec::Vec;
    use core::cell::Cell;

    use super::*;

    #[test]
    fn js_callback_runs_owned_types_natively() {
        let cb0 = JsCallback::new(|| String::from("zero"));
        assert_eq!(cb0.call0(), "zero");

        let cb1 = JsCallback::new(|name: String| format!("hello, {name}"));
        let cloned = cb1.clone();
        assert_eq!(cb1.call1(String::from("mires")), "hello, mires");
        assert_eq!(cloned.call((String::from("react"),)), "hello, react");
        assert_eq!(
            cb1.try_call((String::from("ok"),)).ok().as_deref(),
            Some("hello, ok")
        );

        let cb2 = JsCallback::new(|prefix: String, nums: Vec<u32>| {
            let sum: u32 = nums.into_iter().sum();
            format!("{prefix}={sum}")
        });
        assert_eq!(cb2.call2(String::from("sum"), vec![1, 2, 3]), "sum=6");

        let cb3 = JsCallback::new(|a: u32, b: u32, c: u32| a + b + c);
        assert_eq!(cb3.call3(1, 2, 3), 6);

        let cb4 = JsCallback::new(|a: u32, b: u32, c: u32, d: u32| a + b + c + d);
        assert_eq!(cb4.call4(1, 2, 3, 4), 10);
    }

    #[test]
    fn js_callback_mut_and_once_work_natively() {
        let mut total = 0u32;
        let cb_mut = JsCallback::new_mut(move |delta: u32| {
            total += delta;
            total
        });
        assert_eq!(cb_mut.call1(5), 5);
        assert_eq!(cb_mut.call1(7), 12);

        let seen = Rc::new(Cell::new(0usize));
        let seen_clone = Rc::clone(&seen);
        let cb_once = JsCallback::new_once(move |s: String| {
            seen_clone.set(s.len());
            s.len()
        });
        assert_eq!(cb_once.call1(String::from("abc")), 3);
        assert_eq!(seen.get(), 3);
    }
}
