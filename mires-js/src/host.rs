//! Opaque host values and the small dynamic boundary that typed bindings cannot express.

use core::task::Waker;

/// A Rust value whose in-memory view is also a complete JavaScript host value.
///
/// This trait is sealed. It includes primitives, native host handles, and `&str`, but deliberately
/// excludes owning Rust values such as [`alloc::string::String`] and [`alloc::vec::Vec`]. Erasing
/// an owning value would bypass its Rust representation and `Drop` contract.
pub trait HostValue: sealed::Sealed + Copy {
    /// Whether `value` can be read without violating this Rust type's value contract.
    #[doc(hidden)]
    fn accepts(value: JsValue) -> bool;
}

pub(crate) mod sealed {
    pub trait Sealed {}
    pub trait SealedCallback<Args, R> {}
    pub trait SealedMutCallback<Args, R> {}
    pub trait SealedOnceCallback<Args, R> {}
    pub trait SealedScopedCallback<Args, R> {}
    pub trait SealedScopedMutCallback<Args, R> {}
    pub trait SealedScopedOnceCallback<Args, R> {}
    pub trait SealedArgs {}
}

macro_rules! number_values {
    ($($ty:ty),* $(,)?) => {
        $(
            impl sealed::Sealed for $ty {}

            impl HostValue for $ty {
                fn accepts(value: JsValue) -> bool {
                    value.is_number()
                }
            }
        )*
    };
}

number_values!(f32, f64);

macro_rules! integer_values {
    ($($ty:ty),* $(,)?) => {
        $(
            impl sealed::Sealed for $ty {}

            impl HostValue for $ty {
                fn accepts(value: JsValue) -> bool {
                    if !value.is_number() || !host_is_integer(value) {
                        return false;
                    }
                    let number = host_read::<f64>(value);
                    number >= <$ty>::MIN as f64 && number <= <$ty>::MAX as f64
                }
            }
        )*
    };
}

integer_values!(i8, i16, i32, isize, u8, u16, u32, usize);

macro_rules! bigint_values {
    ($($ty:ty),* $(,)?) => {
        $(
            impl sealed::Sealed for $ty {}

            impl HostValue for $ty {
                fn accepts(value: JsValue) -> bool {
                    host_is_bigint(value)
                        && host_bigint_range(
                            value,
                            JsValue::erase(<$ty>::MIN),
                            JsValue::erase(<$ty>::MAX),
                        )
                }
            }
        )*
    };
}

bigint_values!(i64, i128, u64, u128);

impl sealed::Sealed for bool {}

impl HostValue for bool {
    fn accepts(value: JsValue) -> bool {
        value.is_boolean()
    }
}

impl sealed::Sealed for char {}

impl HostValue for char {
    fn accepts(value: JsValue) -> bool {
        if !value.is_number() || !host_is_integer(value) {
            return false;
        }
        let code = host_read::<f64>(value);
        (0.0..=0x10ffff as f64).contains(&code)
            && !((0xd800 as f64)..=(0xdfff as f64)).contains(&code)
    }
}

impl sealed::Sealed for &str {}

impl HostValue for &str {
    fn accepts(value: JsValue) -> bool {
        value.is_string()
    }
}

/// An opaque JavaScript value.
///
/// This is one transparent machine word because the backend represents a host object as the
/// object itself. Rust code can inspect or retype one only through the safe operations below.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct JsValue {
    handle: crate::HostHandle,
}

#[cfg(not(mires))]
impl JsValue {
    pub(crate) const fn from_handle(handle: crate::HostHandle) -> Self {
        Self { handle }
    }

    pub(crate) const fn into_handle(self) -> crate::HostHandle {
        self.handle
    }
}

#[cfg(test)]
impl JsValue {
    pub(crate) const fn from_raw(raw: u32) -> Self {
        Self {
            handle: crate::HostHandle::from_raw(raw),
        }
    }

    pub(crate) const fn raw(self) -> u32 {
        self.handle.raw()
    }
}

impl sealed::Sealed for crate::HostHandle {}
impl HostValue for crate::HostHandle {
    fn accepts(_: JsValue) -> bool {
        true
    }
}

impl sealed::Sealed for JsValue {}
impl HostValue for JsValue {
    fn accepts(_: JsValue) -> bool {
        true
    }
}

macro_rules! impl_js_value_from_host {
    ($($ty:ty),* $(,)?) => {
        $(
            impl From<$ty> for JsValue {
                fn from(value: $ty) -> Self {
                    Self::erase(value)
                }
            }
        )*
    };
}

impl_js_value_from_host!(
    bool, char, &str, i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64
);

/// Uses JavaScript addition, including string concatenation and primitive conversion.
impl core::ops::Add for JsValue {
    type Output = Self;

    #[cfg_attr(
        mires,
        allow(
            unsafe_code,
            reason = "host marker link_section lowered by rustc_codegen_js"
        )
    )]
    #[cfg_attr(mires, unsafe(link_section = "rcgjs.host.add"))]
    #[inline(never)]
    fn add(self, other: Self) -> Self {
        host_add(self, other)
    }
}

#[cfg_attr(
    mires,
    allow(
        unsafe_code,
        reason = "host marker link_section attributes lowered by rustc_codegen_js"
    )
)]
impl JsValue {
    /// JavaScript `undefined`.
    #[must_use]
    #[cfg_attr(mires, unsafe(link_section = "rcgjs.host.undefined"))]
    #[inline(never)]
    pub fn undefined() -> Self {
        host_undefined()
    }

    /// JavaScript `null`.
    #[must_use]
    #[cfg_attr(mires, unsafe(link_section = "rcgjs.host.null"))]
    #[inline(never)]
    pub fn null() -> Self {
        host_null()
    }

    /// Whether this value is `undefined`.
    #[must_use]
    #[cfg_attr(mires, unsafe(link_section = "rcgjs.host.isundefined"))]
    #[inline(never)]
    pub fn is_undefined(self) -> bool {
        host_is_undefined(self)
    }

    /// Whether this value is `null`.
    #[must_use]
    #[cfg_attr(mires, unsafe(link_section = "rcgjs.host.isnull"))]
    #[inline(never)]
    pub fn is_null(self) -> bool {
        host_is_null(self)
    }

    /// Whether JavaScript considers this value truthy.
    #[must_use]
    #[cfg_attr(mires, unsafe(link_section = "rcgjs.host.truthy"))]
    #[inline(never)]
    pub fn is_truthy(self) -> bool {
        host_is_truthy(self)
    }

    /// Whether this value and `other` are strictly equal.
    #[must_use]
    #[cfg_attr(mires, unsafe(link_section = "rcgjs.host.stricteq"))]
    #[inline(never)]
    pub fn strictly_equals(self, other: Self) -> bool {
        host_strictly_equals(self, other)
    }

    /// JavaScript's `typeof` predicate for booleans.
    #[must_use]
    #[cfg_attr(mires, unsafe(link_section = "rcgjs.host.isboolean"))]
    #[inline(never)]
    pub fn is_boolean(self) -> bool {
        host_is_boolean(self)
    }

    /// JavaScript's `typeof` predicate for numbers.
    #[must_use]
    #[cfg_attr(mires, unsafe(link_section = "rcgjs.host.isnumber"))]
    #[inline(never)]
    pub fn is_number(self) -> bool {
        host_is_number(self)
    }

    /// JavaScript's `typeof` predicate for big integers.
    #[must_use]
    #[cfg_attr(mires, unsafe(link_section = "rcgjs.host.isbigint"))]
    #[inline(never)]
    pub fn is_bigint(self) -> bool {
        host_is_bigint(self)
    }

    /// JavaScript's `typeof` predicate for strings.
    #[must_use]
    #[cfg_attr(mires, unsafe(link_section = "rcgjs.host.isstring"))]
    #[inline(never)]
    pub fn is_string(self) -> bool {
        host_is_string(self)
    }

    /// JavaScript's `typeof` predicate for functions.
    #[must_use]
    #[cfg_attr(mires, unsafe(link_section = "rcgjs.host.isfunction"))]
    #[inline(never)]
    pub fn is_function(self) -> bool {
        host_is_function(self)
    }

    /// Whether the value is a non-null object.
    #[must_use]
    #[cfg_attr(mires, unsafe(link_section = "rcgjs.host.isobject"))]
    #[inline(never)]
    pub fn is_object(self) -> bool {
        host_is_object(self)
    }

    /// Whether the value is an `Error` in the current realm.
    #[must_use]
    #[cfg_attr(mires, unsafe(link_section = "rcgjs.host.iserror"))]
    #[inline(never)]
    pub fn is_error(self) -> bool {
        host_is_error(self)
    }

    /// Erases the Rust view of a host-compatible value.
    #[must_use]
    #[cfg_attr(mires, unsafe(link_section = "rcgjs.host.erase"))]
    #[inline(never)]
    pub fn erase<T: HostValue>(value: T) -> Self {
        host_erase(value)
    }

    /// Reads this host value as `T`, returning the original value if it does not match `T`.
    ///
    /// Unlike [`read`](Self::read), a type mismatch returns `Err(self)` instead of throwing a
    /// `TypeError`.
    pub fn try_read<T: HostValue>(self) -> Result<T, Self> {
        match T::accepts(self) {
            true => Ok(host_read(self)),
            false => Err(self),
        }
    }

    /// Reads this host value as `T`.
    ///
    /// The caller chooses one of the sealed [`HostValue`] representations; typed
    /// [`js_bindings`](crate::js_bindings) should be preferred when the host shape is known
    /// statically.
    #[must_use]
    pub fn read<T: HostValue>(self) -> T {
        match T::accepts(self) {
            true => host_read(self),
            false => host_bad_read(),
        }
    }
}

/// A Rust return type accepted by [`callback`]: either `()` (returning JavaScript `undefined`) or
/// any [`HostValue`] (erased via [`JsValue::erase`]).
///
/// This trait is sealed.
pub trait HostReturn: sealed::Sealed {
    /// Converts this return value into an opaque [`JsValue`].
    #[doc(hidden)]
    fn into_js_value(self) -> JsValue;
}

impl sealed::Sealed for () {}
impl HostReturn for () {
    fn into_js_value(self) -> JsValue {
        JsValue::undefined()
    }
}

impl<T: HostValue> HostReturn for T {
    fn into_js_value(self) -> JsValue {
        JsValue::erase(self)
    }
}

/// A Rust closure convertible into a JavaScript callback via [`callback`].
///
/// This trait is sealed and implemented for `Fn(...) -> R + 'static` closures taking 0 to 4
/// [`HostValue`] arguments and returning any [`HostReturn`].
pub trait IntoJsCallback<Args, R>: sealed::SealedCallback<Args, R> + 'static {
    /// Lowers this closure into a host JavaScript function value.
    #[doc(hidden)]
    fn into_js_callback(self) -> JsValue;

    /// Lowers this closure into a disposable host JavaScript function value.
    #[doc(hidden)]
    fn into_js_disposable_callback(self) -> JsValue;
}

macro_rules! impl_into_js_callback {
    ($cb:ident, $disposable_cb:ident $(, $arg:ident: $ty:ident)* $(,)?) => {
        impl<F, $($ty,)* R> sealed::SealedCallback<($($ty,)*), R> for F
        where
            F: Fn($($ty),*) -> R + 'static,
            $($ty: HostValue,)*
            R: HostReturn,
        {
        }

        impl<F, $($ty,)* R> IntoJsCallback<($($ty,)*), R> for F
        where
            F: Fn($($ty),*) -> R + 'static,
            $($ty: HostValue,)*
            R: HostReturn,
        {
            fn into_js_callback(self) -> JsValue {
                $cb(move |$($arg),*| self($($arg.read()),*).into_js_value())
            }

            fn into_js_disposable_callback(self) -> JsValue {
                $disposable_cb(move |$($arg: JsValue),*| self($($arg.read()),*).into_js_value())
            }
        }
    };
}

impl_into_js_callback!(callback0, host_callback_disposable0);
impl_into_js_callback!(callback1, host_callback_disposable1, a0: A0);
impl_into_js_callback!(callback2, host_callback_disposable2, a0: A0, a1: A1);
impl_into_js_callback!(callback3, host_callback_disposable3, a0: A0, a1: A1, a2: A2);
impl_into_js_callback!(
    callback4,
    host_callback_disposable4,
    a0: A0,
    a1: A1,
    a2: A2,
    a3: A3
);

/// Converts a typed Rust closure taking 0 to 4 [`HostValue`] arguments into a JavaScript callback.
///
/// The closure may return either `()` (producing JavaScript `undefined`) or any [`HostValue`]
/// (erased via [`JsValue::erase`]).
///
/// The callback has the same host-owned capture contract as [`callback0`]: its capture
/// environment is transferred to the host for the rest of the JavaScript realm, and captured Rust
/// destructors are intentionally not run.
#[must_use]
pub fn callback<Args, R, F>(f: F) -> JsValue
where
    F: IntoJsCallback<Args, R>,
{
    f.into_js_callback()
}

/// Converts a mutable Rust closure (`FnMut`) taking 0 to 4 [`HostValue`] arguments and returning
/// `()` or a [`HostValue`] into a JavaScript callback.
///
/// Re-entrant JavaScript calls are rejected at the host boundary by a 1-bit JS re-entrancy guard
/// (`__rt.cb_mut`) rather than aliasing `&mut`. This trait is sealed.
pub trait IntoJsMutCallback<Args, R>: sealed::SealedMutCallback<Args, R> + 'static {
    /// Converts `self` into a re-entrancy-guarded host callback.
    #[doc(hidden)]
    fn into_js_mut_callback(self) -> JsValue;

    /// Converts `self` into a disposable, re-entrancy-guarded host callback.
    #[doc(hidden)]
    fn into_js_disposable_mut_callback(self) -> JsValue;
}

macro_rules! impl_into_js_mut_callback {
    ($cb:ident, $disposable_cb:ident $(, $arg:ident: $ty:ident)* $(,)?) => {
        impl<F, $($ty,)* R> sealed::SealedMutCallback<($($ty,)*), R> for F
        where
            F: FnMut($($ty),*) -> R + 'static,
            $($ty: HostValue,)*
            R: HostReturn,
        {
        }

        impl<F, $($ty,)* R> IntoJsMutCallback<($($ty,)*), R> for F
        where
            F: FnMut($($ty),*) -> R + 'static,
            $($ty: HostValue,)*
            R: HostReturn,
        {
            fn into_js_mut_callback(mut self) -> JsValue {
                $cb(move |$($arg: JsValue),*| self($($arg.read()),*).into_js_value())
            }

            fn into_js_disposable_mut_callback(mut self) -> JsValue {
                $disposable_cb(move |$($arg: JsValue),*| self($($arg.read()),*).into_js_value())
            }
        }
    };
}

impl_into_js_mut_callback!(host_callback_mut0, host_callback_disposable0);
impl_into_js_mut_callback!(host_callback_mut1, host_callback_disposable1, a0: A0);
impl_into_js_mut_callback!(host_callback_mut2, host_callback_disposable2, a0: A0, a1: A1);
impl_into_js_mut_callback!(
    host_callback_mut3,
    host_callback_disposable3,
    a0: A0,
    a1: A1,
    a2: A2
);
impl_into_js_mut_callback!(
    host_callback_mut4,
    host_callback_disposable4,
    a0: A0,
    a1: A1,
    a2: A2,
    a3: A3
);

/// Converts a mutable Rust closure (`FnMut`) taking 0 to 4 [`HostValue`] arguments into a
/// JavaScript callback, guarding mutable captures with a host re-entrancy check.
#[must_use]
pub fn callback_mut<Args, R, F>(f: F) -> JsValue
where
    F: IntoJsMutCallback<Args, R>,
{
    f.into_js_mut_callback()
}

/// Converts a one-shot Rust closure (`FnOnce`) taking 0 to 4 [`HostValue`] arguments and returning
/// `()` or a [`HostValue`] into a JavaScript callback.
///
/// The host wrapper invokes the closure at most once, throws on a second or re-entrant call, and
/// releases captured Rust state deterministically on invocation (or via `FinalizationRegistry` if
/// garbage-collected without being invoked). This trait is sealed.
pub trait IntoJsOnceCallback<Args, R>: sealed::SealedOnceCallback<Args, R> + 'static {
    /// Lowers this one-shot closure into a host JavaScript function value.
    #[doc(hidden)]
    fn into_js_once_callback(self) -> JsValue;
}

macro_rules! impl_into_js_once_callback {
    ($cb:ident $(, $arg:ident: $ty:ident)* $(,)?) => {
        impl<F, $($ty,)* R> sealed::SealedOnceCallback<($($ty,)*), R> for F
        where
            F: FnOnce($($ty),*) -> R + 'static,
            $($ty: HostValue,)*
            R: HostReturn,
        {
        }

        impl<F, $($ty,)* R> IntoJsOnceCallback<($($ty,)*), R> for F
        where
            F: FnOnce($($ty),*) -> R + 'static,
            $($ty: HostValue,)*
            R: HostReturn,
        {
            fn into_js_once_callback(self) -> JsValue {
                let mut slot = Some(self);
                $cb(move |$($arg: JsValue),*| match slot.take() {
                    Some(func) => func($($arg.read()),*).into_js_value(),
                    None => JsValue::undefined(),
                })
            }
        }
    };
}

impl_into_js_once_callback!(host_callback_once0);
impl_into_js_once_callback!(host_callback_once1, a0: A0);
impl_into_js_once_callback!(host_callback_once2, a0: A0, a1: A1);
impl_into_js_once_callback!(host_callback_once3, a0: A0, a1: A1, a2: A2);
impl_into_js_once_callback!(host_callback_once4, a0: A0, a1: A1, a2: A2, a3: A3);

/// Converts a one-shot Rust closure (`FnOnce`) taking 0 to 4 [`HostValue`] arguments into a
/// JavaScript callback with deterministic cleanup on call (and `FinalizationRegistry` fallback).
#[must_use]
pub fn callback_once<Args, R, F>(f: F) -> JsValue
where
    F: IntoJsOnceCallback<Args, R>,
{
    f.into_js_once_callback()
}

/// A non-`'static` shared closure (`Fn`) usable for the synchronous duration of [`with_scoped_fn`].
///
/// This trait is sealed and implemented for `Fn(...) -> R` closures taking 0 to 4 [`HostValue`]
/// arguments and returning any [`HostReturn`].
pub trait IntoScopedJsCallback<Args, R>: sealed::SealedScopedCallback<Args, R> {
    /// Runs `scope` with a JavaScript callback backed by `self`, invalidating it before returning.
    #[doc(hidden)]
    fn with_scoped_js_callback<Out>(self, scope: impl FnOnce(JsFn<Args, R>) -> Out) -> Out;
}

macro_rules! impl_into_scoped_js_callback {
    ($cb:ident $(, $arg:ident: $ty:ident)* $(,)?) => {
        impl<F, $($ty,)* R> sealed::SealedScopedCallback<($($ty,)*), R> for F
        where
            F: Fn($($ty),*) -> R,
            $($ty: HostValue,)*
            R: HostReturn,
        {
        }

        impl<F, $($ty,)* R> IntoScopedJsCallback<($($ty,)*), R> for F
        where
            F: Fn($($ty),*) -> R,
            $($ty: HostValue,)*
            R: HostReturn,
        {
            fn with_scoped_js_callback<Out>(
                self,
                scope: impl FnOnce(JsFn<($($ty,)*), R>) -> Out,
            ) -> Out {
                let mut scope_slot = Some(scope);
                $cb(
                    |$($arg: JsValue),*| self($($arg.read()),*).into_js_value(),
                    |raw: JsValue| match scope_slot.take() {
                        Some(run) => run(JsFn::from_callback_value(raw)),
                        None => unreachable!("mires scoped callback scope invoked more than once"),
                    },
                )
            }
        }
    };
}

impl_into_scoped_js_callback!(host_callback_scoped0);
impl_into_scoped_js_callback!(host_callback_scoped1, a0: A0);
impl_into_scoped_js_callback!(host_callback_scoped2, a0: A0, a1: A1);
impl_into_scoped_js_callback!(host_callback_scoped3, a0: A0, a1: A1, a2: A2);
impl_into_scoped_js_callback!(host_callback_scoped4, a0: A0, a1: A1, a2: A2, a3: A3);

/// A non-`'static` mutable closure (`FnMut`) usable for the synchronous duration of
/// [`with_scoped_fn_mut`].
///
/// This trait is sealed and implemented for `FnMut(...) -> R` closures taking 0 to 4 [`HostValue`]
/// arguments and returning any [`HostReturn`].
pub trait IntoScopedJsMutCallback<Args, R>: sealed::SealedScopedMutCallback<Args, R> {
    /// Runs `scope` with a re-entrancy-guarded JavaScript callback backed by `self`, invalidating
    /// it before returning.
    #[doc(hidden)]
    fn with_scoped_js_mut_callback<Out>(self, scope: impl FnOnce(JsFn<Args, R>) -> Out) -> Out;
}

macro_rules! impl_into_scoped_js_mut_callback {
    ($cb:ident $(, $arg:ident: $ty:ident)* $(,)?) => {
        impl<F, $($ty,)* R> sealed::SealedScopedMutCallback<($($ty,)*), R> for F
        where
            F: FnMut($($ty),*) -> R,
            $($ty: HostValue,)*
            R: HostReturn,
        {
        }

        impl<F, $($ty,)* R> IntoScopedJsMutCallback<($($ty,)*), R> for F
        where
            F: FnMut($($ty),*) -> R,
            $($ty: HostValue,)*
            R: HostReturn,
        {
            fn with_scoped_js_mut_callback<Out>(
                mut self,
                scope: impl FnOnce(JsFn<($($ty,)*), R>) -> Out,
            ) -> Out {
                let mut scope_slot = Some(scope);
                $cb(
                    |$($arg: JsValue),*| self($($arg.read()),*).into_js_value(),
                    |raw: JsValue| match scope_slot.take() {
                        Some(run) => run(JsFn::from_callback_value(raw)),
                        None => unreachable!("mires scoped callback scope invoked more than once"),
                    },
                )
            }
        }
    };
}

impl_into_scoped_js_mut_callback!(host_callback_scoped_mut0);
impl_into_scoped_js_mut_callback!(host_callback_scoped_mut1, a0: A0);
impl_into_scoped_js_mut_callback!(host_callback_scoped_mut2, a0: A0, a1: A1);
impl_into_scoped_js_mut_callback!(host_callback_scoped_mut3, a0: A0, a1: A1, a2: A2);
impl_into_scoped_js_mut_callback!(host_callback_scoped_mut4, a0: A0, a1: A1, a2: A2, a3: A3);

/// A non-`'static` one-shot closure (`FnOnce`) usable for the synchronous duration of
/// [`with_scoped_fn_once`].
///
/// This trait is sealed and implemented for `FnOnce(...) -> R` closures taking 0 to 4
/// [`HostValue`] arguments and returning any [`HostReturn`].
pub trait IntoScopedJsOnceCallback<Args, R>: sealed::SealedScopedOnceCallback<Args, R> {
    /// Runs `scope` with a one-shot JavaScript callback backed by `self`, invalidating it before
    /// returning.
    #[doc(hidden)]
    fn with_scoped_js_once_callback<Out>(self, scope: impl FnOnce(JsFn<Args, R>) -> Out) -> Out;
}

macro_rules! impl_into_scoped_js_once_callback {
    ($cb:ident $(, $arg:ident: $ty:ident)* $(,)?) => {
        impl<F, $($ty,)* R> sealed::SealedScopedOnceCallback<($($ty,)*), R> for F
        where
            F: FnOnce($($ty),*) -> R,
            $($ty: HostValue,)*
            R: HostReturn,
        {
        }

        impl<F, $($ty,)* R> IntoScopedJsOnceCallback<($($ty,)*), R> for F
        where
            F: FnOnce($($ty),*) -> R,
            $($ty: HostValue,)*
            R: HostReturn,
        {
            fn with_scoped_js_once_callback<Out>(
                self,
                scope: impl FnOnce(JsFn<($($ty,)*), R>) -> Out,
            ) -> Out {
                let mut f_slot = Some(self);
                let mut scope_slot = Some(scope);
                $cb(
                    |$($arg: JsValue),*| match f_slot.take() {
                        Some(func) => func($($arg.read()),*).into_js_value(),
                        None => JsValue::undefined(),
                    },
                    |raw: JsValue| match scope_slot.take() {
                        Some(run) => run(JsFn::from_callback_value(raw)),
                        None => unreachable!("mires scoped callback scope invoked more than once"),
                    },
                )
            }
        }
    };
}

impl_into_scoped_js_once_callback!(host_callback_scoped_once0);
impl_into_scoped_js_once_callback!(host_callback_scoped_once1, a0: A0);
impl_into_scoped_js_once_callback!(host_callback_scoped_once2, a0: A0, a1: A1);
impl_into_scoped_js_once_callback!(host_callback_scoped_once3, a0: A0, a1: A1, a2: A2);
impl_into_scoped_js_once_callback!(host_callback_scoped_once4, a0: A0, a1: A1, a2: A2, a3: A3);

/// Exposes a non-`'static` `Fn` closure to synchronous JavaScript for the duration of `scope`.
///
/// The [`JsFn`] passed to `scope` is invalidated in a `finally` block before `with_scoped_fn`
/// returns or unwinds, so any retained JS reference throws if invoked after the scope ends, while
/// `f` stays on the Rust stack and drops normally.
pub fn with_scoped_fn<Args, R, F, Out>(f: F, scope: impl FnOnce(JsFn<Args, R>) -> Out) -> Out
where
    F: IntoScopedJsCallback<Args, R>,
{
    f.with_scoped_js_callback(scope)
}

/// Exposes a non-`'static` `FnMut` closure to synchronous JavaScript for the duration of `scope`.
///
/// Guards against both re-entrant invocation and invocation after `scope` returns or unwinds.
pub fn with_scoped_fn_mut<Args, R, F, Out>(f: F, scope: impl FnOnce(JsFn<Args, R>) -> Out) -> Out
where
    F: IntoScopedJsMutCallback<Args, R>,
{
    f.with_scoped_js_mut_callback(scope)
}

/// Exposes a non-`'static` `FnOnce` closure to synchronous JavaScript for the duration of `scope`.
///
/// Guards against multiple/re-entrant invocation and invocation after `scope` returns or unwinds;
/// if never called inside `scope`, `f` is still dropped normally on the Rust stack.
pub fn with_scoped_fn_once<Args, R, F, Out>(f: F, scope: impl FnOnce(JsFn<Args, R>) -> Out) -> Out
where
    F: IntoScopedJsOnceCallback<Args, R>,
{
    f.with_scoped_js_once_callback(scope)
}

/// A Rust return type accepted when invoking a [`JsFn`] from Rust or awaiting a
/// [`TypedPromise`](crate::TypedPromise): either `()` (ignoring the JavaScript return value) or
/// any [`HostValue`] (checked and read via [`JsValue::read`] / [`JsValue::try_read`]).
///
/// This trait is sealed.
pub trait HostCallReturn: sealed::Sealed + Sized {
    /// Converts the raw JavaScript return value into `Self`.
    #[doc(hidden)]
    fn from_js_value(value: JsValue) -> Self;

    /// Converts the raw JavaScript return value into `Self`, returning `Err(value)` if it does
    /// not match `Self`'s runtime host representation.
    #[doc(hidden)]
    fn try_from_js_value(value: JsValue) -> Result<Self, JsValue>;
}

impl HostCallReturn for () {
    fn from_js_value(_: JsValue) {}

    fn try_from_js_value(_: JsValue) -> Result<Self, JsValue> {
        Ok(())
    }
}

impl<T: HostValue> HostCallReturn for T {
    fn from_js_value(value: JsValue) -> Self {
        value.read()
    }

    fn try_from_js_value(value: JsValue) -> Result<Self, JsValue> {
        value.try_read()
    }
}

/// Argument tuple passed when invoking a [`JsFn`] from Rust (`()` through 4-tuples of
/// [`HostValue`]).
///
/// This trait is sealed.
pub trait JsFnArgs: sealed::SealedArgs + Copy {
    /// Calls JavaScript function `func` with `this = undefined` and these positional arguments.
    #[doc(hidden)]
    fn invoke_raw(self, func: JsValue) -> JsValue;
}

macro_rules! impl_js_fn_args {
    ($($idx:tt: $ty:ident),* $(,)?) => {
        impl<$($ty: HostValue),*> sealed::SealedArgs for ($($ty,)*) {}

        impl<$($ty: HostValue),*> JsFnArgs for ($($ty,)*) {
            fn invoke_raw(self, func: JsValue) -> JsValue {
                invoke(func, JsValue::undefined(), &[$(JsValue::erase(self.$idx)),*])
            }
        }
    };
}

impl_js_fn_args!();
impl_js_fn_args!(0: A0);
impl_js_fn_args!(0: A0, 1: A1);
impl_js_fn_args!(0: A0, 1: A1, 2: A2);
impl_js_fn_args!(0: A0, 1: A1, 2: A2, 3: A3);

/// A typed JavaScript function handle taking argument tuple `Args` and returning `Ret`.
///
/// At runtime this is a single transparent host function reference (`HostHandle`) with zero
/// wrapper overhead. In generated TypeScript declarations (`.d.ts` / `.d.mts`), `JsFn<(A, B), R>`
/// emits `(arg0: A, arg1: B) => R`, and `JsFn<(), ()>` emits `() => void`.
///
/// `JsFn` works symmetrically across the JS↔Rust boundary:
/// - **Rust → JS**: construct a typed callback with [`JsFn::new`] and return it from `#[js_export]`.
/// - **JS → Rust**: accept `JsFn<Args, Ret>` (or `Option<JsFn<Args, Ret>>` for optional props like
///   `onClick`) in exported functions or structs and invoke it via [`call`](Self::call),
///   [`try_call`](Self::try_call), or [`call0`](Self::call0)..[`call4`](Self::call4).
#[repr(transparent)]
pub struct JsFn<Args, Ret = ()> {
    handle: crate::HostHandle,
    _marker: core::marker::PhantomData<fn(Args) -> Ret>,
}

impl<Args, Ret> Clone for JsFn<Args, Ret> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Args, Ret> Copy for JsFn<Args, Ret> {}

impl<Args, Ret> sealed::Sealed for JsFn<Args, Ret> {}

impl<Args, Ret> HostValue for JsFn<Args, Ret> {
    fn accepts(value: JsValue) -> bool {
        value.is_function()
    }
}

impl<Args, Ret> JsFn<Args, Ret> {
    /// Creates a typed JavaScript callback from a Rust closure taking 0 to 4 [`HostValue`]
    /// arguments and returning `()` or a [`HostValue`].
    #[must_use]
    pub fn new<F>(f: F) -> Self
    where
        F: IntoJsCallback<Args, Ret>,
    {
        Self::from_callback_value(f.into_js_callback())
    }

    /// Creates a typed JavaScript callback from a mutable Rust closure (`FnMut`) taking 0 to 4
    /// [`HostValue`] arguments and returning `()` or a [`HostValue`].
    ///
    /// Re-entrant JavaScript dispatch is rejected at the host boundary by a 1-bit re-entrancy
    /// guard (`__rt.cb_mut`).
    #[must_use]
    pub fn new_mut<F>(f: F) -> Self
    where
        F: IntoJsMutCallback<Args, Ret>,
    {
        Self::from_callback_value(f.into_js_mut_callback())
    }

    /// Creates a typed one-shot JavaScript callback from a `FnOnce` Rust closure taking 0 to 4
    /// [`HostValue`] arguments and returning `()` or a [`HostValue`].
    ///
    /// Invoking the callback runs `f` once and immediately releases its captures; a second or
    /// re-entrant invocation throws in JavaScript. If never called, captured Rust resources are
    /// released when the JS function is garbage-collected via `FinalizationRegistry`.
    #[must_use]
    pub fn new_once<F>(f: F) -> Self
    where
        F: IntoJsOnceCallback<Args, Ret>,
    {
        Self::from_callback_value(f.into_js_once_callback())
    }

    /// Creates a [`DisposableCallback`] from a shared `Fn` closure whose captured Rust state is
    /// deterministically released when disposed or dropped.
    #[must_use]
    pub fn new_disposable<F>(f: F) -> DisposableCallback<Args, Ret>
    where
        F: IntoJsCallback<Args, Ret>,
    {
        DisposableCallback::new(f)
    }

    /// Creates a [`DisposableCallback`] from a mutable `FnMut` closure whose captured Rust state
    /// is deterministically released when disposed or dropped.
    #[must_use]
    pub fn new_disposable_mut<F>(f: F) -> DisposableCallback<Args, Ret>
    where
        F: IntoJsMutCallback<Args, Ret>,
    {
        DisposableCallback::new_mut(f)
    }

    /// Exposes a non-`'static` `Fn` closure to synchronous JavaScript for the duration of `scope`.
    pub fn with_scoped<F, Out>(f: F, scope: impl FnOnce(Self) -> Out) -> Out
    where
        F: IntoScopedJsCallback<Args, Ret>,
    {
        with_scoped_fn(f, scope)
    }

    /// Exposes a non-`'static` `FnMut` closure to synchronous JavaScript for the duration of
    /// `scope`.
    pub fn with_scoped_mut<F, Out>(f: F, scope: impl FnOnce(Self) -> Out) -> Out
    where
        F: IntoScopedJsMutCallback<Args, Ret>,
    {
        with_scoped_fn_mut(f, scope)
    }

    /// Exposes a non-`'static` `FnOnce` closure to synchronous JavaScript for the duration of
    /// `scope`.
    pub fn with_scoped_once<F, Out>(f: F, scope: impl FnOnce(Self) -> Out) -> Out
    where
        F: IntoScopedJsOnceCallback<Args, Ret>,
    {
        with_scoped_fn_once(f, scope)
    }

    fn from_callback_value(value: JsValue) -> Self {
        #[cfg(mires)]
        {
            host_read(value)
        }
        #[cfg(not(mires))]
        {
            Self {
                handle: value.into_handle(),
                _marker: core::marker::PhantomData,
            }
        }
    }

    /// Erases this typed function handle to an opaque [`JsValue`].
    #[must_use]
    pub fn as_value(self) -> JsValue {
        self.handle.as_value()
    }

    /// Consumes this typed function handle and returns it as a [`JsValue`].
    #[must_use]
    pub fn into_value(self) -> JsValue {
        self.as_value()
    }

    /// Wraps a [`JsValue`] as a typed [`JsFn`] if `typeof value === "function"`.
    #[must_use]
    pub fn from_value(value: JsValue) -> Option<Self> {
        value.try_read().ok()
    }

    /// Invokes this JavaScript function with tuple `args` and converts its return value to `Ret`.
    pub fn call(self, args: Args) -> Ret
    where
        Args: JsFnArgs,
        Ret: HostCallReturn,
    {
        Ret::from_js_value(args.invoke_raw(self.as_value()))
    }

    /// Invokes this JavaScript function with tuple `args`, catching synchronous JavaScript
    /// exceptions as `Err(JsValue)`.
    pub fn try_call(self, args: Args) -> Result<Ret, JsValue>
    where
        Args: JsFnArgs,
        Ret: HostCallReturn,
    {
        try_host(move || args.invoke_raw(self.as_value())).map(Ret::from_js_value)
    }
}

macro_rules! impl_js_fn_call {
    ($call:ident, $try_call:ident, $arity:literal $(, $arg:ident: $ty:ident)* $(,)?) => {
        impl<$($ty: HostValue,)* Ret: HostCallReturn> JsFn<($($ty,)*), Ret> {
            #[doc = concat!("Invokes a ", $arity, "-argument JavaScript function.")]
            pub fn $call(self $(, $arg: $ty)*) -> Ret {
                self.call(($($arg,)*))
            }

            #[doc = concat!(
                "Invokes a ",
                $arity,
                "-argument JavaScript function, catching synchronous JS exceptions."
            )]
            pub fn $try_call(self $(, $arg: $ty)*) -> Result<Ret, JsValue> {
                self.try_call(($($arg,)*))
            }
        }
    };
}

impl_js_fn_call!(call0, try_call0, "zero");
impl_js_fn_call!(call1, try_call1, "one", a0: A0);
impl_js_fn_call!(call2, try_call2, "two", a0: A0, a1: A1);
impl_js_fn_call!(call3, try_call3, "three", a0: A0, a1: A1, a2: A2);
impl_js_fn_call!(call4, try_call4, "four", a0: A0, a1: A1, a2: A2, a3: A3);

impl<Args, Ret> From<JsFn<Args, Ret>> for JsValue {
    fn from(value: JsFn<Args, Ret>) -> Self {
        value.as_value()
    }
}

impl<Args, Ret> TryFrom<JsValue> for JsFn<Args, Ret> {
    type Error = JsValue;

    fn try_from(value: JsValue) -> Result<Self, Self::Error> {
        value.try_read()
    }
}

/// A leaked disposable JavaScript callback handle returned by [`DisposableCallback::forget`].
///
/// Unlike [`DisposableCallback`], dropping a `DisposableFn` does **not** automatically dispose
/// the underlying host closure; ownership has been transferred to JavaScript or to a caller-managed
/// guard. Call [`dispose_handle`](Self::dispose_handle) when deterministic cleanup is needed.
#[repr(transparent)]
pub struct DisposableFn<Args, Ret = ()>(JsFn<Args, Ret>);

impl<Args, Ret> Clone for DisposableFn<Args, Ret> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Args, Ret> Copy for DisposableFn<Args, Ret> {}

impl<Args, Ret> core::ops::Deref for DisposableFn<Args, Ret> {
    type Target = JsFn<Args, Ret>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<Args, Ret> DisposableFn<Args, Ret> {
    /// Returns the underlying typed [`JsFn`] handle.
    #[must_use]
    pub const fn as_fn(self) -> JsFn<Args, Ret> {
        self.0
    }

    /// Consumes this handle and returns the underlying typed [`JsFn`].
    #[must_use]
    pub const fn into_fn(self) -> JsFn<Args, Ret> {
        self.0
    }

    /// Erases this callback handle to an opaque [`JsValue`].
    #[must_use]
    pub fn as_value(self) -> JsValue {
        self.0.as_value()
    }

    /// Consumes this handle and returns it as an opaque [`JsValue`].
    #[must_use]
    pub fn into_value(self) -> JsValue {
        self.0.as_value()
    }

    /// Invokes `.dispose()` on the underlying disposable host callback (no-op on native host
    /// builds).
    pub fn dispose_handle(self) {
        #[cfg(mires)]
        {
            js_callback_dispose(self.0.as_value());
        }
        #[cfg(not(mires))]
        {
            let _ = self.0;
        }
    }
}

impl<Args, Ret> From<DisposableFn<Args, Ret>> for JsFn<Args, Ret> {
    fn from(value: DisposableFn<Args, Ret>) -> Self {
        value.0
    }
}

impl<Args, Ret> From<DisposableFn<Args, Ret>> for JsValue {
    fn from(value: DisposableFn<Args, Ret>) -> Self {
        value.as_value()
    }
}

/// An owned JavaScript callback handle that deterministically disposes its captured Rust closure
/// when dropped or when [`dispose`](Self::dispose) is called.
///
/// At runtime this is a zero-overhead `#[repr(transparent)]` wrapper around [`JsFn<Args, Ret>`].
/// Dropping a `DisposableCallback` invokes `f.dispose()` on the host `__rt.cb_disposable` wrapper,
/// marking the callback dead (future JS calls throw), unregistering its `FinalizationRegistry`
/// fallback, and immediately running the closure's Rust `Drop` glue. Call
/// [`forget`](Self::forget) to transfer ownership to JavaScript as a [`DisposableFn`] without
/// disposing on Rust drop.
#[repr(transparent)]
pub struct DisposableCallback<Args, Ret = ()> {
    func: JsFn<Args, Ret>,
}

impl<Args, Ret> DisposableCallback<Args, Ret> {
    /// Creates a disposable callback from a shared `Fn` closure taking 0 to 4 [`HostValue`]
    /// arguments and returning `()` or a [`HostValue`].
    #[must_use]
    pub fn new<F>(f: F) -> Self
    where
        F: IntoJsCallback<Args, Ret>,
    {
        Self {
            func: JsFn::from_callback_value(f.into_js_disposable_callback()),
        }
    }

    /// Creates a disposable callback from a mutable `FnMut` closure taking 0 to 4 [`HostValue`]
    /// arguments and returning `()` or a [`HostValue`].
    #[must_use]
    pub fn new_mut<F>(f: F) -> Self
    where
        F: IntoJsMutCallback<Args, Ret>,
    {
        Self {
            func: JsFn::from_callback_value(f.into_js_disposable_mut_callback()),
        }
    }

    /// Returns a typed [`JsFn`] handle referring to this callback.
    #[must_use]
    pub fn as_fn(&self) -> JsFn<Args, Ret> {
        self.func
    }

    /// Erases this callback handle to an opaque [`JsValue`].
    #[must_use]
    pub fn as_value(&self) -> JsValue {
        self.func.as_value()
    }

    /// Disposes this callback immediately, releasing its captured Rust state.
    pub fn dispose(self) {
        drop(self);
    }

    /// Transfers ownership of this callback to JavaScript without disposing it on Rust drop,
    /// returning a [`DisposableFn`] handle that can still be explicitly disposed later.
    #[must_use]
    pub fn forget(self) -> DisposableFn<Args, Ret> {
        let func = self.func;
        core::mem::forget(self);
        DisposableFn(func)
    }

    fn dispose_inner(&self) {
        #[cfg(mires)]
        {
            js_callback_dispose(self.func.as_value());
        }
        #[cfg(not(mires))]
        {
            let _ = self.func;
        }
    }
}

impl<Args, Ret> Drop for DisposableCallback<Args, Ret> {
    fn drop(&mut self) {
        self.dispose_inner();
    }
}

#[cfg(test)]
impl<Args, Ret> DisposableCallback<Args, Ret> {
    pub(crate) fn from_raw_for_test(raw: u32) -> Self {
        Self {
            func: JsFn {
                handle: crate::HostHandle::from_raw(raw),
                _marker: core::marker::PhantomData,
            },
        }
    }
}

#[cfg(mires)]
crate::js_bindings! {
    #[js(method = "dispose")]
    fn js_callback_dispose(callback: JsValue);
}

/// Converts a Rust closure with no arguments into a JavaScript callback.
///
/// The callback transfers its capture environment to the host for the rest of the JavaScript
/// realm. Captured Rust destructors are intentionally not run. Capture primitives and host-owned
/// values only; use a separate explicit cleanup operation for resources that need deterministic
/// release.
#[must_use]
pub fn callback0<F>(f: F) -> JsValue
where
    F: Fn() -> JsValue + 'static,
{
    host_callback0(f)
}

/// Converts a Rust closure with one argument into a JavaScript callback.
///
/// The callback has the same host-owned capture contract as [`callback0`].
#[must_use]
pub fn callback1<F>(f: F) -> JsValue
where
    F: Fn(JsValue) -> JsValue + 'static,
{
    host_callback1(f)
}

/// Converts a Rust closure with two arguments into a JavaScript callback.
///
/// The callback has the same host-owned capture contract as [`callback0`].
#[must_use]
pub fn callback2<F>(f: F) -> JsValue
where
    F: Fn(JsValue, JsValue) -> JsValue + 'static,
{
    host_callback2(f)
}

/// Converts a Rust closure with three arguments into a JavaScript callback.
///
/// The callback has the same host-owned capture contract as [`callback0`].
#[must_use]
pub fn callback3<F>(f: F) -> JsValue
where
    F: Fn(JsValue, JsValue, JsValue) -> JsValue + 'static,
{
    host_callback3(f)
}

/// Converts a Rust closure with four arguments into a JavaScript callback.
///
/// The callback has the same host-owned capture contract as [`callback0`].
#[must_use]
pub fn callback4<F>(f: F) -> JsValue
where
    F: Fn(JsValue, JsValue, JsValue, JsValue) -> JsValue + 'static,
{
    host_callback4(f)
}

/// Calls `function` with an explicit `this` value and positional arguments.
#[must_use]
#[cfg_attr(
    mires,
    allow(
        unsafe_code,
        reason = "host marker link_section lowered by rustc_codegen_js"
    )
)]
#[cfg_attr(mires, unsafe(link_section = "rcgjs.host.invoke"))]
#[inline(never)]
pub fn invoke(function: JsValue, this: JsValue, arguments: &[JsValue]) -> JsValue {
    host_invoke(function, this, arguments)
}

/// Constructs a value dynamically, using `constructor` and positional arguments.
#[must_use]
#[cfg_attr(
    mires,
    allow(
        unsafe_code,
        reason = "host marker link_section lowered by rustc_codegen_js"
    )
)]
#[cfg_attr(mires, unsafe(link_section = "rcgjs.host.construct"))]
#[inline(never)]
pub fn construct(constructor: JsValue, arguments: &[JsValue]) -> JsValue {
    host_construct(constructor, arguments)
}

/// Runs one host operation and catches a synchronous JavaScript exception.
pub fn try_host<F>(f: F) -> Result<JsValue, JsValue>
where
    F: Fn() -> JsValue,
{
    host_try(f)
}

/// Throws `value` as a synchronous JavaScript exception.
pub fn throw_value(value: JsValue) -> ! {
    host_throw(value)
}

/// Aborts the Rust program with `message` via `__rt.js_abort`, without running `Drop` handlers.
///
/// Unlike [`throw_value`], the thrown error is registered as a compiler abort (`__rt.abort_error`),
/// so every unwind frame rethrows it immediately without running cleanup.
#[cfg_attr(
    mires,
    allow(
        unsafe_code,
        reason = "host marker link_section lowered by rustc_codegen_js"
    )
)]
#[cfg_attr(mires, unsafe(link_section = "rcgjs.host.abort"))]
#[inline(never)]
pub fn abort(message: &str) -> ! {
    host_abort(message)
}

macro_rules! js_obj_marker {
    (wide $name:ident $(, $k:ident, $v:ident)* $(,)?) => {
        js_obj_marker!(
            #[expect(
                clippy::too_many_arguments,
                reason = "variadic-by-arity JS object literal host marker"
            )]
            $name $(, $k, $v)*
        );
    };
    ($(#[$meta:meta])* $name:ident $(, $k:ident, $v:ident)* $(,)?) => {
        #[doc = concat!(
            "Constructs a plain JavaScript object literal via `rcgjs.host.objlit`."
        )]
        #[must_use]
        $(#[$meta])*
        #[cfg_attr(
            mires,
            allow(
                unsafe_code,
                reason = "host marker link_section lowered by rustc_codegen_js"
            )
        )]
        #[cfg_attr(mires, unsafe(link_section = "rcgjs.host.objlit"))]
        #[cfg_attr(mires, inline(never))]
        pub fn $name($($k: &str, $v: JsValue),*) -> crate::JsObject {
            $(let _ = ($k, $v);)*
            panic!(concat!(
                "mires::",
                stringify!($name),
                " is only available on the mires JS target"
            ))
        }
    };
}

js_obj_marker!(js_obj0);
js_obj_marker!(js_obj1, k0, v0);
js_obj_marker!(js_obj2, k0, v0, k1, v1);
js_obj_marker!(js_obj3, k0, v0, k1, v1, k2, v2);
js_obj_marker!(wide js_obj4, k0, v0, k1, v1, k2, v2, k3, v3);
js_obj_marker!(wide js_obj5, k0, v0, k1, v1, k2, v2, k3, v3, k4, v4);
js_obj_marker!(wide js_obj6, k0, v0, k1, v1, k2, v2, k3, v3, k4, v4, k5, v5);
js_obj_marker!(wide js_obj7, k0, v0, k1, v1, k2, v2, k3, v3, k4, v4, k5, v5, k6, v6);
js_obj_marker!(wide js_obj8, k0, v0, k1, v1, k2, v2, k3, v3, k4, v4, k5, v5, k6, v6, k7, v7);
js_obj_marker!(wide js_obj9, k0, v0, k1, v1, k2, v2, k3, v3, k4, v4, k5, v5, k6, v6, k7, v7, k8, v8);
js_obj_marker!(
    wide js_obj10, k0, v0, k1, v1, k2, v2, k3, v3, k4, v4, k5, v5, k6, v6, k7, v7, k8, v8, k9, v9
);
js_obj_marker!(
    wide js_obj11, k0, v0, k1, v1, k2, v2, k3, v3, k4, v4, k5, v5, k6, v6, k7, v7, k8, v8, k9, v9,
    k10, v10
);
js_obj_marker!(
    wide js_obj12, k0, v0, k1, v1, k2, v2, k3, v3, k4, v4, k5, v5, k6, v6, k7, v7, k8, v8, k9, v9,
    k10, v10, k11, v11
);

macro_rules! js_arr_marker {
    (wide $name:ident $(, $v:ident)* $(,)?) => {
        js_arr_marker!(
            #[expect(
                clippy::too_many_arguments,
                reason = "variadic-by-arity JS array literal host marker"
            )]
            $name $(, $v)*
        );
    };
    ($(#[$meta:meta])* $name:ident $(, $v:ident)* $(,)?) => {
        #[doc = concat!(
            "Constructs a JavaScript array literal via `rcgjs.host.arrlit`."
        )]
        #[must_use]
        $(#[$meta])*
        #[cfg_attr(
            mires,
            allow(
                unsafe_code,
                reason = "host marker link_section lowered by rustc_codegen_js"
            )
        )]
        #[cfg_attr(mires, unsafe(link_section = "rcgjs.host.arrlit"))]
        #[cfg_attr(mires, inline(never))]
        pub fn $name($($v: JsValue),*) -> JsValue {
            $(let _ = $v;)*
            panic!(concat!(
                "mires::",
                stringify!($name),
                " is only available on the mires JS target"
            ))
        }
    };
}

js_arr_marker!(js_arr0);
js_arr_marker!(js_arr1, v0);
js_arr_marker!(js_arr2, v0, v1);
js_arr_marker!(js_arr3, v0, v1, v2);
js_arr_marker!(js_arr4, v0, v1, v2, v3);
js_arr_marker!(js_arr5, v0, v1, v2, v3, v4);
js_arr_marker!(js_arr6, v0, v1, v2, v3, v4, v5);
js_arr_marker!(js_arr7, v0, v1, v2, v3, v4, v5, v6);
js_arr_marker!(wide js_arr8, v0, v1, v2, v3, v4, v5, v6, v7);
js_arr_marker!(wide js_arr9, v0, v1, v2, v3, v4, v5, v6, v7, v8);
js_arr_marker!(wide js_arr10, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9);
js_arr_marker!(wide js_arr11, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10);
js_arr_marker!(wide js_arr12, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11);
js_arr_marker!(wide js_arr13, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12);
js_arr_marker!(wide js_arr14, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13);
js_arr_marker!(wide js_arr15, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14);
js_arr_marker!(wide js_arr16, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15);

/// Reads `arr[idx]` directly via `rcgjs.host.slotget`.
#[must_use]
#[cfg_attr(
    mires,
    allow(
        unsafe_code,
        reason = "host marker link_section lowered by rustc_codegen_js"
    )
)]
#[cfg_attr(mires, unsafe(link_section = "rcgjs.host.slotget"))]
#[cfg_attr(mires, inline(never))]
pub fn js_slot_get(arr: JsValue, idx: u32) -> JsValue {
    let _ = (arr, idx);
    panic!("mires::js_slot_get is only available on the mires JS target")
}

/// Writes `arr[idx] = val` directly via `rcgjs.host.slotset`.
#[cfg_attr(
    mires,
    allow(
        unsafe_code,
        reason = "host marker link_section lowered by rustc_codegen_js"
    )
)]
#[cfg_attr(mires, unsafe(link_section = "rcgjs.host.slotset"))]
#[cfg_attr(mires, inline(never))]
pub fn js_slot_set(arr: JsValue, idx: u32, val: JsValue) {
    let _ = (arr, idx, val);
    panic!("mires::js_slot_set is only available on the mires JS target")
}

/// Reads `obj.key` (or `obj[key]`) directly via `rcgjs.host.propget`.
#[must_use]
#[cfg_attr(
    mires,
    allow(
        unsafe_code,
        reason = "host marker link_section lowered by rustc_codegen_js"
    )
)]
#[cfg_attr(mires, unsafe(link_section = "rcgjs.host.propget"))]
#[cfg_attr(mires, inline(never))]
pub fn js_prop_get(obj: JsValue, key: &str) -> JsValue {
    let _ = (obj, key);
    panic!("mires::js_prop_get is only available on the mires JS target")
}

/// Writes `obj.key = val` (or `obj[key] = val`) directly via `rcgjs.host.propset`.
#[cfg_attr(
    mires,
    allow(
        unsafe_code,
        reason = "host marker link_section lowered by rustc_codegen_js"
    )
)]
#[cfg_attr(mires, unsafe(link_section = "rcgjs.host.propset"))]
#[cfg_attr(mires, inline(never))]
pub fn js_prop_set(obj: JsValue, key: &str, val: JsValue) {
    let _ = (obj, key, val);
    panic!("mires::js_prop_set is only available on the mires JS target")
}

/// Converts an owned `Vec<T>` of opaque host handles into a JavaScript array with zero element
/// copying in `NativeVec` speed mode via `rcgjs.host.vecarr` (falling back to a safe loop when
/// `NativeVec` is disabled).
#[must_use]
#[cfg_attr(
    mires,
    allow(
        unsafe_code,
        reason = "host marker link_section lowered by rustc_codegen_js"
    )
)]
#[cfg_attr(mires, unsafe(link_section = "rcgjs.host.vecarr"))]
#[cfg_attr(mires, inline(never))]
pub fn vec_into_js_array<T: HostValue + Copy>(vec: alloc::vec::Vec<T>) -> JsValue {
    let mut arr = crate::JsArray::<JsValue>::new();
    for item in vec {
        arr.push(JsValue::erase(item));
    }
    arr.as_value()
}

macro_rules! marker {
    ($vis:vis $name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $result:ty)?, $section:literal) => {
        #[cfg_attr(
            mires,
            allow(
                unsafe_code,
                reason = "host marker link_section lowered by rustc_codegen_js"
            )
        )]
        #[cfg_attr(mires, unsafe(link_section = $section))]
        #[inline(never)]
        $vis fn $name($($arg: $ty),*) $(-> $result)? {
            $(let _ = $arg;)*
            unreachable!("mires-js host markers are only meaningful to rustc_codegen_js")
        }
    };
}

marker!(host_undefined() -> JsValue, "rcgjs.host.undefined");
marker!(host_null() -> JsValue, "rcgjs.host.null");
marker!(
    pub(crate) host_base64_url(value: crate::JsUint8Array) -> crate::JsString,
    "rcgjs.host.base64url"
);
marker!(
    pub(crate) host_base64_url_native(value: crate::JsUint8Array) -> crate::JsString,
    "rcgjs.host.base64urlnative"
);
marker!(
    pub(crate) host_base64_url_supported() -> bool,
    "rcgjs.host.base64urlsupported"
);
marker!(
    pub(crate) host_u8array_from_bytes(bytes: &[u8]) -> crate::JsUint8Array,
    "rcgjs.host.u8arrayfrombytes"
);
marker!(
    pub(crate) host_u8array_length(value: crate::JsUint8Array) -> usize,
    "rcgjs.host.u8arraylength"
);
marker!(
    pub(crate) host_u8array_into_bytes(source: crate::JsUint8Array, destination: &mut [u8]),
    "rcgjs.host.u8arrayintobytes"
);
marker!(host_is_undefined(value: JsValue) -> bool, "rcgjs.host.isundefined");
marker!(host_is_null(value: JsValue) -> bool, "rcgjs.host.isnull");
marker!(host_is_truthy(value: JsValue) -> bool, "rcgjs.host.truthy");
marker!(host_add(value: JsValue, other: JsValue) -> JsValue, "rcgjs.host.add");
marker!(host_strictly_equals(value: JsValue, other: JsValue) -> bool, "rcgjs.host.stricteq");
marker!(host_is_boolean(value: JsValue) -> bool, "rcgjs.host.isboolean");
marker!(host_is_number(value: JsValue) -> bool, "rcgjs.host.isnumber");
marker!(host_is_string(value: JsValue) -> bool, "rcgjs.host.isstring");
marker!(host_is_function(value: JsValue) -> bool, "rcgjs.host.isfunction");
marker!(host_is_object(value: JsValue) -> bool, "rcgjs.host.isobject");
marker!(host_is_error(value: JsValue) -> bool, "rcgjs.host.iserror");
marker!(host_is_bigint(value: JsValue) -> bool, "rcgjs.host.isbigint");
marker!(host_is_integer(value: JsValue) -> bool, "rcgjs.host.isinteger");
marker!(
    host_bigint_range(value: JsValue, min: JsValue, max: JsValue) -> bool,
    "rcgjs.host.bigintrange"
);
marker!(host_bad_read() -> !, "rcgjs.host.badread");

#[cfg_attr(
    mires,
    allow(
        unsafe_code,
        reason = "host marker link_section lowered by rustc_codegen_js"
    )
)]
#[cfg_attr(mires, unsafe(link_section = "rcgjs.host.erase"))]
#[inline(never)]
fn host_erase<T: HostValue>(value: T) -> JsValue {
    let _ = value;
    unreachable!("mires-js host markers are only meaningful to rustc_codegen_js")
}

#[cfg_attr(
    mires,
    allow(
        unsafe_code,
        reason = "host marker link_section lowered by rustc_codegen_js"
    )
)]
#[cfg_attr(mires, unsafe(link_section = "rcgjs.host.read"))]
#[inline(never)]
fn host_read<T: HostValue>(value: JsValue) -> T {
    let _ = value;
    unreachable!("mires-js host markers are only meaningful to rustc_codegen_js")
}

macro_rules! host_callback_marker {
    ($name:ident, $section:literal $(, $arg_ty:ty => $dummy:expr)* $(,)?) => {
        #[cfg_attr(
            mires,
            allow(
                unsafe_code,
                reason = "host marker link_section lowered by rustc_codegen_js"
            )
        )]
        #[cfg_attr(mires, unsafe(link_section = $section))]
        #[inline(never)]
        fn $name<F>(f: F) -> JsValue
        where
            F: Fn($($arg_ty),*) -> JsValue,
        {
            let result = f($($dummy),*);
            core::mem::forget(f);
            result
        }
    };
}

host_callback_marker!(host_callback0, "rcgjs.host.callback0");
host_callback_marker!(host_callback1, "rcgjs.host.callback1", JsValue => JsValue::undefined());
host_callback_marker!(
    host_callback2,
    "rcgjs.host.callback2",
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined()
);
host_callback_marker!(
    host_callback3,
    "rcgjs.host.callback3",
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined()
);
host_callback_marker!(
    host_callback4,
    "rcgjs.host.callback4",
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined()
);

macro_rules! host_callback_mut_marker {
    ($name:ident $(, $arg_ty:ty => $dummy:expr)* $(,)?) => {
        #[cfg_attr(
            mires,
            allow(
                unsafe_code,
                reason = "host marker link_section lowered by rustc_codegen_js"
            )
        )]
        #[cfg_attr(mires, unsafe(link_section = "rcgjs.host.callbackmut"))]
        #[inline(never)]
        fn $name<F>(mut f: F) -> JsValue
        where
            F: FnMut($($arg_ty),*) -> JsValue,
        {
            #[cfg(mires)]
            {
                let result = f($($dummy),*);
                core::mem::forget(f);
                result
            }
            #[cfg(not(mires))]
            {
                let _ = &mut f;
                unreachable!("mires-js host markers are only meaningful to rustc_codegen_js")
            }
        }
    };
}

host_callback_mut_marker!(host_callback_mut0);
host_callback_mut_marker!(host_callback_mut1, JsValue => JsValue::undefined());
host_callback_mut_marker!(
    host_callback_mut2,
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined()
);
host_callback_mut_marker!(
    host_callback_mut3,
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined()
);
host_callback_mut_marker!(
    host_callback_mut4,
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined()
);

macro_rules! host_callback_drop_marker {
    ($name:ident, $section:literal $(, $arg_ty:ty => $dummy:expr)* $(,)?) => {
        #[cfg_attr(
            mires,
            allow(
                unsafe_code,
                reason = "host marker link_section lowered by rustc_codegen_js"
            )
        )]
        #[cfg_attr(mires, unsafe(link_section = $section))]
        #[inline(never)]
        fn $name<F>(mut f: F) -> JsValue
        where
            F: FnMut($($arg_ty),*) -> JsValue,
        {
            #[cfg(mires)]
            {
                // Intentionally drop `f` (do NOT `mem::forget`) so rustc monomorphizes `DropGlue(F)`
                // for `__rt.cb_once` / `__rt.cb_disposable` cleanup callbacks.
                f($($dummy),*)
            }
            #[cfg(not(mires))]
            {
                let _ = &mut f;
                unreachable!("mires-js host markers are only meaningful to rustc_codegen_js")
            }
        }
    };
}

host_callback_drop_marker!(host_callback_once0, "rcgjs.host.callbackonce");
host_callback_drop_marker!(
    host_callback_once1,
    "rcgjs.host.callbackonce",
    JsValue => JsValue::undefined()
);
host_callback_drop_marker!(
    host_callback_once2,
    "rcgjs.host.callbackonce",
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined()
);
host_callback_drop_marker!(
    host_callback_once3,
    "rcgjs.host.callbackonce",
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined()
);
host_callback_drop_marker!(
    host_callback_once4,
    "rcgjs.host.callbackonce",
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined()
);

host_callback_drop_marker!(host_callback_disposable0, "rcgjs.host.callbackdisposable");
host_callback_drop_marker!(
    host_callback_disposable1,
    "rcgjs.host.callbackdisposable",
    JsValue => JsValue::undefined()
);
host_callback_drop_marker!(
    host_callback_disposable2,
    "rcgjs.host.callbackdisposable",
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined()
);
host_callback_drop_marker!(
    host_callback_disposable3,
    "rcgjs.host.callbackdisposable",
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined()
);
host_callback_drop_marker!(
    host_callback_disposable4,
    "rcgjs.host.callbackdisposable",
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined()
);

macro_rules! host_callback_scoped_fn_marker {
    ($name:ident $(, $arg_ty:ty => $dummy:expr)* $(,)?) => {
        #[cfg_attr(
            mires,
            allow(
                unsafe_code,
                reason = "host marker link_section lowered by rustc_codegen_js"
            )
        )]
        #[cfg_attr(mires, unsafe(link_section = "rcgjs.host.callbackscoped"))]
        #[inline(never)]
        fn $name<F, S, Out>(f: F, mut scope: S) -> Out
        where
            F: Fn($($arg_ty),*) -> JsValue,
            S: FnMut(JsValue) -> Out,
        {
            #[cfg(mires)]
            {
                let _ = f($($dummy),*);
                scope(JsValue::undefined())
            }
            #[cfg(not(mires))]
            {
                let _ = (f, &mut scope);
                unreachable!("mires-js host markers are only meaningful to rustc_codegen_js")
            }
        }
    };
}

host_callback_scoped_fn_marker!(host_callback_scoped0);
host_callback_scoped_fn_marker!(host_callback_scoped1, JsValue => JsValue::undefined());
host_callback_scoped_fn_marker!(
    host_callback_scoped2,
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined()
);
host_callback_scoped_fn_marker!(
    host_callback_scoped3,
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined()
);
host_callback_scoped_fn_marker!(
    host_callback_scoped4,
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined()
);

macro_rules! host_callback_scoped_mut_marker {
    ($name:ident, $section:literal $(, $arg_ty:ty => $dummy:expr)* $(,)?) => {
        #[cfg_attr(
            mires,
            allow(
                unsafe_code,
                reason = "host marker link_section lowered by rustc_codegen_js"
            )
        )]
        #[cfg_attr(mires, unsafe(link_section = $section))]
        #[inline(never)]
        fn $name<F, S, Out>(mut f: F, mut scope: S) -> Out
        where
            F: FnMut($($arg_ty),*) -> JsValue,
            S: FnMut(JsValue) -> Out,
        {
            #[cfg(mires)]
            {
                let _ = f($($dummy),*);
                scope(JsValue::undefined())
            }
            #[cfg(not(mires))]
            {
                let _ = (&mut f, &mut scope);
                unreachable!("mires-js host markers are only meaningful to rustc_codegen_js")
            }
        }
    };
}

host_callback_scoped_mut_marker!(host_callback_scoped_mut0, "rcgjs.host.callbackscopedmut");
host_callback_scoped_mut_marker!(
    host_callback_scoped_mut1,
    "rcgjs.host.callbackscopedmut",
    JsValue => JsValue::undefined()
);
host_callback_scoped_mut_marker!(
    host_callback_scoped_mut2,
    "rcgjs.host.callbackscopedmut",
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined()
);
host_callback_scoped_mut_marker!(
    host_callback_scoped_mut3,
    "rcgjs.host.callbackscopedmut",
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined()
);
host_callback_scoped_mut_marker!(
    host_callback_scoped_mut4,
    "rcgjs.host.callbackscopedmut",
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined()
);

host_callback_scoped_mut_marker!(host_callback_scoped_once0, "rcgjs.host.callbackscopedonce");
host_callback_scoped_mut_marker!(
    host_callback_scoped_once1,
    "rcgjs.host.callbackscopedonce",
    JsValue => JsValue::undefined()
);
host_callback_scoped_mut_marker!(
    host_callback_scoped_once2,
    "rcgjs.host.callbackscopedonce",
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined()
);
host_callback_scoped_mut_marker!(
    host_callback_scoped_once3,
    "rcgjs.host.callbackscopedonce",
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined()
);
host_callback_scoped_mut_marker!(
    host_callback_scoped_once4,
    "rcgjs.host.callbackscopedonce",
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined(),
    JsValue => JsValue::undefined()
);

marker!(
    host_invoke(function: JsValue, this: JsValue, arguments: &[JsValue]) -> JsValue,
    "rcgjs.host.invoke"
);
marker!(
    host_construct(constructor: JsValue, arguments: &[JsValue]) -> JsValue,
    "rcgjs.host.construct"
);

#[cfg_attr(
    mires,
    allow(
        unsafe_code,
        reason = "host marker link_section lowered by rustc_codegen_js"
    )
)]
#[cfg_attr(mires, unsafe(link_section = "rcgjs.host.try"))]
#[inline(never)]
fn host_try<F>(f: F) -> Result<JsValue, JsValue>
where
    F: Fn() -> JsValue,
{
    Ok(f())
}

marker!(host_throw(value: JsValue) -> !, "rcgjs.host.throw");
marker!(host_abort(message: &str) -> !, "rcgjs.host.abort");

/// Creates the executor's callback-backed local waker.
pub(crate) fn local_waker<F>(f: F) -> Waker
where
    F: Fn() + 'static,
{
    host_local_waker(f)
}

#[cfg_attr(
    mires,
    allow(
        unsafe_code,
        reason = "host marker link_section lowered by rustc_codegen_js"
    )
)]
#[cfg_attr(mires, unsafe(link_section = "rcgjs.host.localwaker"))]
#[inline(never)]
fn host_local_waker<F>(f: F) -> Waker
where
    F: Fn(),
{
    f();
    Waker::noop().clone()
}

/// Schedules `f` in a microtask.
pub(crate) fn microtask<F>(f: F)
where
    F: Fn(),
{
    host_microtask(f)
}

#[cfg_attr(
    mires,
    allow(
        unsafe_code,
        reason = "host marker link_section lowered by rustc_codegen_js"
    )
)]
#[cfg_attr(mires, unsafe(link_section = "rcgjs.host.microtask"))]
#[inline(never)]
fn host_microtask<F>(f: F)
where
    F: Fn(),
{
    f();
}

/// Calls `f` with a Promise's value and success flag.
pub(crate) fn on_settled<F>(value: JsValue, f: F)
where
    F: Fn(JsValue, bool),
{
    host_on_settled(value, f)
}

#[cfg_attr(
    mires,
    allow(
        unsafe_code,
        reason = "host marker link_section lowered by rustc_codegen_js"
    )
)]
#[cfg_attr(mires, unsafe(link_section = "rcgjs.host.settled"))]
#[inline(never)]
fn host_on_settled<F>(value: JsValue, f: F)
where
    F: Fn(JsValue, bool),
{
    f(value, true);
}

/// Converts a resolver/rejecter registration closure into a Promise.
pub(crate) fn promise_new<F>(f: F) -> JsValue
where
    F: FnOnce(JsValue, JsValue),
{
    host_promise_new(f)
}

#[cfg_attr(
    mires,
    allow(
        unsafe_code,
        reason = "host marker link_section lowered by rustc_codegen_js"
    )
)]
#[cfg_attr(mires, unsafe(link_section = "rcgjs.host.promise"))]
#[inline(never)]
fn host_promise_new<F>(f: F) -> JsValue
where
    F: FnOnce(JsValue, JsValue),
{
    f(JsValue::undefined(), JsValue::undefined());
    JsValue::undefined()
}

/// Schedules one browser task using `MessageChannel`.
pub(crate) fn task<F>(f: F)
where
    F: Fn(),
{
    host_task(f)
}

#[cfg_attr(
    mires,
    allow(
        unsafe_code,
        reason = "host marker link_section lowered by rustc_codegen_js"
    )
)]
#[cfg_attr(mires, unsafe(link_section = "rcgjs.host.task"))]
#[inline(never)]
fn host_task<F>(f: F)
where
    F: Fn(),
{
    f();
}

#[cfg(test)]
mod js_fn_mut_tests {
    use super::{callback_mut, JsFn};

    #[test]
    fn js_fn_new_mut_and_callback_mut_compile_for_zero_to_four_args() {
        let check_all = || {
            let mut count = 0_i32;
            let _f0: JsFn<(), i32> = JsFn::new_mut(move || {
                count += 1;
                count
            });

            let mut acc = 10_i32;
            let _f1: JsFn<(i32,), i32> = JsFn::new_mut(move |delta: i32| {
                acc += delta;
                acc
            });

            let mut last = 0_i32;
            let _f2: JsFn<(i32, i32), ()> = JsFn::new_mut(move |a: i32, b: i32| {
                last += a + b;
                let _ = last;
            });

            let mut total = 0_i32;
            let _cb = callback_mut::<(i32, i32, i32), i32, _>(move |a, b, c| {
                total += a + b + c;
                total
            });

            let mut sum4 = 0_i32;
            let _f4: JsFn<(i32, i32, i32, i32), i32> = JsFn::new_mut(move |a, b, c, d| {
                sum4 += a + b + c + d;
                sum4
            });
        };
        let _ = check_all;
    }

    #[forbid(unsafe_code)]
    mod unified_closure_bridge_tests {
        use alloc::string::String;
        use alloc::vec::Vec;

        use super::super::{
            callback_once, with_scoped_fn, with_scoped_fn_mut, with_scoped_fn_once,
            DisposableCallback, DisposableFn, JsFn,
        };

        #[test]
        fn callback_once_and_js_fn_new_once_compile_for_zero_to_four_args() {
            let check_all = || {
                let owned0 = String::from("zero");
                let _f0: JsFn<(), usize> = JsFn::new_once(move || owned0.len());

                let owned1 = Vec::from([1_i32, 2, 3]);
                let _f1: JsFn<(i32,), i32> = JsFn::new_once(move |x: i32| {
                    let sum: i32 = owned1.into_iter().sum();
                    sum + x
                });

                let owned2 = String::from("two");
                let _f2: JsFn<(i32, i32), ()> = JsFn::new_once(move |a: i32, b: i32| {
                    let _ = (owned2, a + b);
                });

                let owned3 = String::from("three");
                let _cb3 = callback_once::<(i32, i32, i32), i32, _>(move |a, b, c| {
                    let n = owned3.len() as i32;
                    a + b + c + n
                });

                let owned4 = String::from("four");
                let _f4: JsFn<(i32, i32, i32, i32), i32> = JsFn::new_once(move |a, b, c, d| {
                    let n = owned4.len() as i32;
                    a + b + c + d + n
                });
            };
            let _ = check_all;
        }

        #[test]
        fn disposable_callback_apis_compile_and_round_trip_on_host() {
            let check_all = || {
                let d0: DisposableCallback<(), i32> = DisposableCallback::new(|| 1_i32);
                let _fn0: JsFn<(), i32> = d0.as_fn();
                let _val0 = d0.as_value();
                d0.dispose();

                let mut hits = 0_i32;
                let d1: DisposableCallback<(i32,), i32> =
                    DisposableCallback::new_mut(move |delta: i32| {
                        hits += delta;
                        hits
                    });
                let leaked: DisposableFn<(i32,), i32> = d1.forget();
                let _fn_ref: &JsFn<(i32,), i32> = &leaked;
                let _fn_val: JsFn<(i32,), i32> = leaked.into_fn();
                leaked.dispose_handle();

                let d2 = JsFn::<(i32, i32), ()>::new_disposable(|_a: i32, _b: i32| {});
                drop(d2);

                let mut acc = 0_i32;
                let d3 = JsFn::<(i32, i32, i32), i32>::new_disposable_mut(move |a, b, c| {
                    acc += a + b + c;
                    acc
                });
                d3.dispose();
            };
            let _ = check_all;

            assert_eq!(
                core::mem::size_of::<DisposableCallback<(i32,), ()>>(),
                core::mem::size_of::<JsFn<(i32,), ()>>()
            );
            assert_eq!(
                core::mem::size_of::<DisposableFn<(i32,), ()>>(),
                core::mem::size_of::<JsFn<(i32,), ()>>()
            );

            let cb = DisposableCallback::<(i32,), ()>::from_raw_for_test(42);
            assert_eq!(cb.as_value().raw(), 42);
            assert_eq!(cb.as_fn().as_value().raw(), 42);
            let leaked: DisposableFn<(i32,), ()> = cb.forget();
            assert_eq!(leaked.as_value().raw(), 42);
            assert_eq!(leaked.as_fn().as_value().raw(), 42);
            assert_eq!(leaked.into_fn().as_value().raw(), 42);
            leaked.dispose_handle();

            let cb2 = DisposableCallback::<(), ()>::from_raw_for_test(99);
            cb2.dispose();
            let cb3 = DisposableCallback::<(), ()>::from_raw_for_test(100);
            drop(cb3);
        }

        #[test]
        fn non_static_scoped_closures_compile_under_forbid_unsafe() {
            fn check_borrowed_scopes(prefix: &str, out_buf: &mut Vec<i32>) -> usize {
                let base = prefix.len() as i32;
                let a = with_scoped_fn(
                    |x: i32| x + base,
                    |cb: JsFn<(i32,), i32>| cb.call1(10) as usize,
                );
                let mut total = 0_i32;
                with_scoped_fn_mut(
                    |x: i32, y: i32| {
                        total += x + y + base;
                        out_buf.push(total);
                    },
                    |cb| {
                        cb.call2(1, 2);
                    },
                );
                let b = total as usize;
                let owned = String::from(prefix);
                let c = with_scoped_fn_once(
                    |x: i32, y: i32, z: i32| {
                        let len = owned.len() as i32;
                        x + y + z + len
                    },
                    |cb| cb.call3(1, 2, 3) as usize,
                );
                let d = JsFn::<(), i32>::with_scoped(|| base, |cb| cb.call0() as usize);
                let mut counter = 0_i32;
                let e = JsFn::<(i32, i32, i32, i32), i32>::with_scoped_mut(
                    |w, x, y, z| {
                        counter += w + x + y + z + base;
                        counter
                    },
                    |cb| cb.call4(1, 2, 3, 4) as usize,
                );
                let owned2 = String::from(prefix);
                let f = JsFn::<(), usize>::with_scoped_once(move || owned2.len(), |cb| cb.call0());
                a + b + c + d + e + f
            }
            let _keep: fn(&str, &mut Vec<i32>) -> usize = check_borrowed_scopes;
        }

        #[test]
        fn js_value_from_host_primitives_and_str_typecheck() {
            use super::super::JsValue;

            fn check_from_impls(s: &str) -> [JsValue; 17] {
                [
                    JsValue::from(true),
                    JsValue::from('🦀'),
                    JsValue::from("hi"),
                    JsValue::from(s),
                    JsValue::from(1_i8),
                    JsValue::from(2_i16),
                    JsValue::from(42_i32),
                    JsValue::from(4_i64),
                    JsValue::from(5_i128),
                    JsValue::from(6_isize),
                    JsValue::from(7_u8),
                    JsValue::from(8_u16),
                    JsValue::from(9_u32),
                    JsValue::from(10_u64),
                    JsValue::from(11_u128),
                    JsValue::from(12_usize),
                    JsValue::from(1.5_f64),
                ]
            }

            fn check_f32() -> JsValue {
                JsValue::from(0.5_f32)
            }

            let _keep: fn(&str) -> [JsValue; 17] = check_from_impls;
            let _keep_f32: fn() -> JsValue = check_f32;
        }

        #[test]
        #[should_panic(expected = "mires-js host markers are only meaningful to rustc_codegen_js")]
        fn callback_once_panics_cleanly_on_host() {
            let _ = callback_once(|| {});
        }

        #[test]
        #[should_panic(expected = "mires-js host markers are only meaningful to rustc_codegen_js")]
        fn with_scoped_fn_panics_cleanly_on_host() {
            let local = 7_i32;
            with_scoped_fn(|| local, |_cb| ());
        }

        #[test]
        fn fast_ast_host_primitives_typecheck_under_forbid_unsafe() {
            use super::super::{
                js_arr0, js_arr1, js_arr16, js_arr2, js_obj0, js_obj1, js_obj12, js_obj2,
                js_prop_get, js_prop_set, js_slot_get, js_slot_set, JsValue,
            };

            fn check_fast_ops(v: JsValue) {
                let _ = js_obj0();
                let _ = js_obj1("a", v);
                let _ = js_obj2("a", v, "data-id", v);
                let _ = js_obj12(
                    "k0", v, "k1", v, "k2", v, "k3", v, "k4", v, "k5", v, "k6", v, "k7", v, "k8",
                    v, "k9", v, "k10", v, "k11", v,
                );
                let _ = js_arr0();
                let _ = js_arr1(v);
                let _ = js_arr2(v, v);
                let _ = js_arr16(v, v, v, v, v, v, v, v, v, v, v, v, v, v, v, v);
                let _ = js_slot_get(v, 0);
                js_slot_set(v, 0, v);
                let _ = js_prop_get(v, "current");
                js_prop_set(v, "current", v);
            }
            let _keep: fn(JsValue) = check_fast_ops;
        }

        #[test]
        #[should_panic(expected = "only available on the mires JS target")]
        fn js_obj0_panics_cleanly_on_host() {
            let _ = super::super::js_obj0();
        }
    }
}
