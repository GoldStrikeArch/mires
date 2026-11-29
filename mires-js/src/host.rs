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
    #[allow(dead_code, reason = "opaque host value handle lowered by backend")]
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
}

impl<F, R> sealed::SealedCallback<(), R> for F
where
    F: Fn() -> R + 'static,
    R: HostReturn,
{
}

impl<F, R> IntoJsCallback<(), R> for F
where
    F: Fn() -> R + 'static,
    R: HostReturn,
{
    fn into_js_callback(self) -> JsValue {
        callback0(move || self().into_js_value())
    }
}

impl<F, A0, R> sealed::SealedCallback<(A0,), R> for F
where
    F: Fn(A0) -> R + 'static,
    A0: HostValue,
    R: HostReturn,
{
}

impl<F, A0, R> IntoJsCallback<(A0,), R> for F
where
    F: Fn(A0) -> R + 'static,
    A0: HostValue,
    R: HostReturn,
{
    fn into_js_callback(self) -> JsValue {
        callback1(move |a0| self(a0.read()).into_js_value())
    }
}

impl<F, A0, A1, R> sealed::SealedCallback<(A0, A1), R> for F
where
    F: Fn(A0, A1) -> R + 'static,
    A0: HostValue,
    A1: HostValue,
    R: HostReturn,
{
}

impl<F, A0, A1, R> IntoJsCallback<(A0, A1), R> for F
where
    F: Fn(A0, A1) -> R + 'static,
    A0: HostValue,
    A1: HostValue,
    R: HostReturn,
{
    fn into_js_callback(self) -> JsValue {
        callback2(move |a0, a1| self(a0.read(), a1.read()).into_js_value())
    }
}

impl<F, A0, A1, A2, R> sealed::SealedCallback<(A0, A1, A2), R> for F
where
    F: Fn(A0, A1, A2) -> R + 'static,
    A0: HostValue,
    A1: HostValue,
    A2: HostValue,
    R: HostReturn,
{
}

impl<F, A0, A1, A2, R> IntoJsCallback<(A0, A1, A2), R> for F
where
    F: Fn(A0, A1, A2) -> R + 'static,
    A0: HostValue,
    A1: HostValue,
    A2: HostValue,
    R: HostReturn,
{
    fn into_js_callback(self) -> JsValue {
        callback3(move |a0, a1, a2| self(a0.read(), a1.read(), a2.read()).into_js_value())
    }
}

impl<F, A0, A1, A2, A3, R> sealed::SealedCallback<(A0, A1, A2, A3), R> for F
where
    F: Fn(A0, A1, A2, A3) -> R + 'static,
    A0: HostValue,
    A1: HostValue,
    A2: HostValue,
    A3: HostValue,
    R: HostReturn,
{
}

impl<F, A0, A1, A2, A3, R> IntoJsCallback<(A0, A1, A2, A3), R> for F
where
    F: Fn(A0, A1, A2, A3) -> R + 'static,
    A0: HostValue,
    A1: HostValue,
    A2: HostValue,
    A3: HostValue,
    R: HostReturn,
{
    fn into_js_callback(self) -> JsValue {
        callback4(move |a0, a1, a2, a3| {
            self(a0.read(), a1.read(), a2.read(), a3.read()).into_js_value()
        })
    }
}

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
/// Captures are guarded by [`core::cell::RefCell`] so re-entrant JavaScript calls panic rather than
/// aliasing `&mut`. This trait is sealed.
pub trait IntoJsMutCallback<Args, R>: sealed::SealedMutCallback<Args, R> {
    /// Boxes `self` behind a [`core::cell::RefCell`] and converts it into a host callback.
    #[doc(hidden)]
    fn into_js_mut_callback(self) -> JsValue;
}

impl<F, R> sealed::SealedMutCallback<(), R> for F
where
    F: FnMut() -> R + 'static,
    R: HostReturn,
{
}

impl<F, R> IntoJsMutCallback<(), R> for F
where
    F: FnMut() -> R + 'static,
    R: HostReturn,
{
    fn into_js_mut_callback(self) -> JsValue {
        let cell = core::cell::RefCell::new(self);
        callback0(move || (cell.borrow_mut())().into_js_value())
    }
}

impl<F, A0, R> sealed::SealedMutCallback<(A0,), R> for F
where
    F: FnMut(A0) -> R + 'static,
    A0: HostValue,
    R: HostReturn,
{
}

impl<F, A0, R> IntoJsMutCallback<(A0,), R> for F
where
    F: FnMut(A0) -> R + 'static,
    A0: HostValue,
    R: HostReturn,
{
    fn into_js_mut_callback(self) -> JsValue {
        let cell = core::cell::RefCell::new(self);
        callback1(move |a0| (cell.borrow_mut())(a0.read()).into_js_value())
    }
}

impl<F, A0, A1, R> sealed::SealedMutCallback<(A0, A1), R> for F
where
    F: FnMut(A0, A1) -> R + 'static,
    A0: HostValue,
    A1: HostValue,
    R: HostReturn,
{
}

impl<F, A0, A1, R> IntoJsMutCallback<(A0, A1), R> for F
where
    F: FnMut(A0, A1) -> R + 'static,
    A0: HostValue,
    A1: HostValue,
    R: HostReturn,
{
    fn into_js_mut_callback(self) -> JsValue {
        let cell = core::cell::RefCell::new(self);
        callback2(move |a0, a1| (cell.borrow_mut())(a0.read(), a1.read()).into_js_value())
    }
}

impl<F, A0, A1, A2, R> sealed::SealedMutCallback<(A0, A1, A2), R> for F
where
    F: FnMut(A0, A1, A2) -> R + 'static,
    A0: HostValue,
    A1: HostValue,
    A2: HostValue,
    R: HostReturn,
{
}

impl<F, A0, A1, A2, R> IntoJsMutCallback<(A0, A1, A2), R> for F
where
    F: FnMut(A0, A1, A2) -> R + 'static,
    A0: HostValue,
    A1: HostValue,
    A2: HostValue,
    R: HostReturn,
{
    fn into_js_mut_callback(self) -> JsValue {
        let cell = core::cell::RefCell::new(self);
        callback3(move |a0, a1, a2| {
            (cell.borrow_mut())(a0.read(), a1.read(), a2.read()).into_js_value()
        })
    }
}

impl<F, A0, A1, A2, A3, R> sealed::SealedMutCallback<(A0, A1, A2, A3), R> for F
where
    F: FnMut(A0, A1, A2, A3) -> R + 'static,
    A0: HostValue,
    A1: HostValue,
    A2: HostValue,
    A3: HostValue,
    R: HostReturn,
{
}

impl<F, A0, A1, A2, A3, R> IntoJsMutCallback<(A0, A1, A2, A3), R> for F
where
    F: FnMut(A0, A1, A2, A3) -> R + 'static,
    A0: HostValue,
    A1: HostValue,
    A2: HostValue,
    A3: HostValue,
    R: HostReturn,
{
    fn into_js_mut_callback(self) -> JsValue {
        let cell = core::cell::RefCell::new(self);
        callback4(move |a0, a1, a2, a3| {
            (cell.borrow_mut())(a0.read(), a1.read(), a2.read(), a3.read()).into_js_value()
        })
    }
}

/// Converts a mutable Rust closure (`FnMut`) taking 0 to 4 [`HostValue`] arguments into a
/// JavaScript callback, guarding mutable captures with [`core::cell::RefCell`] against re-entrant
/// invocation.
#[must_use]
pub fn callback_mut<Args, R, F>(f: F) -> JsValue
where
    F: IntoJsMutCallback<Args, R>,
{
    f.into_js_mut_callback()
}

/// A Rust return type accepted when invoking a [`JsFn`] from Rust: either `()` (ignoring the
/// JavaScript return value) or any [`HostValue`] (checked and read via [`JsValue::read`]).
///
/// This trait is sealed.
pub trait HostCallReturn: sealed::Sealed {
    /// Converts the raw JavaScript return value into `Self`.
    #[doc(hidden)]
    fn from_js_value(value: JsValue) -> Self;
}

impl HostCallReturn for () {
    fn from_js_value(_: JsValue) {}
}

impl<T: HostValue> HostCallReturn for T {
    fn from_js_value(value: JsValue) -> Self {
        value.read()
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

impl sealed::SealedArgs for () {}
impl JsFnArgs for () {
    fn invoke_raw(self, func: JsValue) -> JsValue {
        invoke(func, JsValue::undefined(), &[])
    }
}

impl<A0: HostValue> sealed::SealedArgs for (A0,) {}
impl<A0: HostValue> JsFnArgs for (A0,) {
    fn invoke_raw(self, func: JsValue) -> JsValue {
        invoke(func, JsValue::undefined(), &[JsValue::erase(self.0)])
    }
}

impl<A0: HostValue, A1: HostValue> sealed::SealedArgs for (A0, A1) {}
impl<A0: HostValue, A1: HostValue> JsFnArgs for (A0, A1) {
    fn invoke_raw(self, func: JsValue) -> JsValue {
        invoke(
            func,
            JsValue::undefined(),
            &[JsValue::erase(self.0), JsValue::erase(self.1)],
        )
    }
}

impl<A0: HostValue, A1: HostValue, A2: HostValue> sealed::SealedArgs for (A0, A1, A2) {}
impl<A0: HostValue, A1: HostValue, A2: HostValue> JsFnArgs for (A0, A1, A2) {
    fn invoke_raw(self, func: JsValue) -> JsValue {
        invoke(
            func,
            JsValue::undefined(),
            &[
                JsValue::erase(self.0),
                JsValue::erase(self.1),
                JsValue::erase(self.2),
            ],
        )
    }
}

impl<A0: HostValue, A1: HostValue, A2: HostValue, A3: HostValue> sealed::SealedArgs
    for (A0, A1, A2, A3)
{
}
impl<A0: HostValue, A1: HostValue, A2: HostValue, A3: HostValue> JsFnArgs for (A0, A1, A2, A3) {
    fn invoke_raw(self, func: JsValue) -> JsValue {
        invoke(
            func,
            JsValue::undefined(),
            &[
                JsValue::erase(self.0),
                JsValue::erase(self.1),
                JsValue::erase(self.2),
                JsValue::erase(self.3),
            ],
        )
    }
}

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
    /// Captures are guarded by [`core::cell::RefCell`] so re-entrant JavaScript dispatch cannot
    /// alias `&mut` references.
    #[must_use]
    pub fn new_mut<F>(f: F) -> Self
    where
        F: IntoJsMutCallback<Args, Ret>,
    {
        Self::from_callback_value(f.into_js_mut_callback())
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

impl<Ret: HostCallReturn> JsFn<(), Ret> {
    /// Invokes a zero-argument JavaScript function.
    pub fn call0(self) -> Ret {
        self.call(())
    }

    /// Invokes a zero-argument JavaScript function, catching synchronous JS exceptions.
    pub fn try_call0(self) -> Result<Ret, JsValue> {
        self.try_call(())
    }
}

impl<A0: HostValue, Ret: HostCallReturn> JsFn<(A0,), Ret> {
    /// Invokes a one-argument JavaScript function.
    pub fn call1(self, a0: A0) -> Ret {
        self.call((a0,))
    }

    /// Invokes a one-argument JavaScript function, catching synchronous JS exceptions.
    pub fn try_call1(self, a0: A0) -> Result<Ret, JsValue> {
        self.try_call((a0,))
    }
}

impl<A0: HostValue, A1: HostValue, Ret: HostCallReturn> JsFn<(A0, A1), Ret> {
    /// Invokes a two-argument JavaScript function.
    pub fn call2(self, a0: A0, a1: A1) -> Ret {
        self.call((a0, a1))
    }

    /// Invokes a two-argument JavaScript function, catching synchronous JS exceptions.
    pub fn try_call2(self, a0: A0, a1: A1) -> Result<Ret, JsValue> {
        self.try_call((a0, a1))
    }
}

impl<A0: HostValue, A1: HostValue, A2: HostValue, Ret: HostCallReturn> JsFn<(A0, A1, A2), Ret> {
    /// Invokes a three-argument JavaScript function.
    pub fn call3(self, a0: A0, a1: A1, a2: A2) -> Ret {
        self.call((a0, a1, a2))
    }

    /// Invokes a three-argument JavaScript function, catching synchronous JS exceptions.
    pub fn try_call3(self, a0: A0, a1: A1, a2: A2) -> Result<Ret, JsValue> {
        self.try_call((a0, a1, a2))
    }
}

impl<A0: HostValue, A1: HostValue, A2: HostValue, A3: HostValue, Ret: HostCallReturn>
    JsFn<(A0, A1, A2, A3), Ret>
{
    /// Invokes a four-argument JavaScript function.
    pub fn call4(self, a0: A0, a1: A1, a2: A2, a3: A3) -> Ret {
        self.call((a0, a1, a2, a3))
    }

    /// Invokes a four-argument JavaScript function, catching synchronous JS exceptions.
    pub fn try_call4(self, a0: A0, a1: A1, a2: A2, a3: A3) -> Result<Ret, JsValue> {
        self.try_call((a0, a1, a2, a3))
    }
}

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

macro_rules! marker {
    ($name:ident($($arg:ident: $ty:ty),* $(,)?) -> $result:ty, $section:literal, $body:block) => {
        #[cfg_attr(
            mires,
            allow(
                unsafe_code,
                reason = "host marker link_section lowered by rustc_codegen_js"
            )
        )]
        #[cfg_attr(mires, unsafe(link_section = $section))]
        #[inline(never)]
        fn $name($($arg: $ty),*) -> $result $body
    };
}

marker!(host_undefined() -> JsValue, "rcgjs.host.undefined", {
    unreachable!("mires-js host markers are only meaningful to rustc_codegen_js")
});
marker!(host_null() -> JsValue, "rcgjs.host.null", {
    unreachable!("mires-js host markers are only meaningful to rustc_codegen_js")
});

#[cfg_attr(
    mires,
    allow(
        unsafe_code,
        reason = "host marker link_section lowered by rustc_codegen_js"
    )
)]
#[cfg_attr(mires, unsafe(link_section = "rcgjs.host.base64url"))]
#[inline(never)]
pub(crate) fn host_base64_url(value: crate::JsUint8Array) -> crate::JsString {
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
#[cfg_attr(mires, unsafe(link_section = "rcgjs.host.base64urlnative"))]
#[inline(never)]
pub(crate) fn host_base64_url_native(value: crate::JsUint8Array) -> crate::JsString {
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
#[cfg_attr(mires, unsafe(link_section = "rcgjs.host.base64urlsupported"))]
#[inline(never)]
pub(crate) fn host_base64_url_supported() -> bool {
    unreachable!("mires-js host markers are only meaningful to rustc_codegen_js")
}

#[cfg_attr(
    mires,
    allow(
        unsafe_code,
        reason = "host marker link_section lowered by rustc_codegen_js"
    )
)]
#[cfg_attr(mires, unsafe(link_section = "rcgjs.host.u8arrayfrombytes"))]
#[inline(never)]
pub(crate) fn host_u8array_from_bytes(bytes: &[u8]) -> crate::JsUint8Array {
    let _ = bytes;
    unreachable!("mires-js host markers are only meaningful to rustc_codegen_js")
}

#[cfg_attr(
    mires,
    allow(
        unsafe_code,
        reason = "host marker link_section lowered by rustc_codegen_js"
    )
)]
#[cfg_attr(mires, unsafe(link_section = "rcgjs.host.u8arraylength"))]
#[inline(never)]
pub(crate) fn host_u8array_length(value: crate::JsUint8Array) -> usize {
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
#[cfg_attr(mires, unsafe(link_section = "rcgjs.host.u8arrayintobytes"))]
#[inline(never)]
pub(crate) fn host_u8array_into_bytes(source: crate::JsUint8Array, destination: &mut [u8]) {
    let _ = (source, destination);
    unreachable!("mires-js host markers are only meaningful to rustc_codegen_js")
}
marker!(
    host_is_undefined(value: JsValue) -> bool,
    "rcgjs.host.isundefined",
    {
        let _ = value;
        unreachable!("mires-js host markers are only meaningful to rustc_codegen_js")
    }
);
marker!(host_is_null(value: JsValue) -> bool, "rcgjs.host.isnull", {
    let _ = value;
    unreachable!("mires-js host markers are only meaningful to rustc_codegen_js")
});
marker!(
    host_is_truthy(value: JsValue) -> bool,
    "rcgjs.host.truthy",
    {
        let _ = value;
        unreachable!("mires-js host markers are only meaningful to rustc_codegen_js")
    }
);
marker!(
    host_add(value: JsValue, other: JsValue) -> JsValue,
    "rcgjs.host.add",
    {
        let _ = (value, other);
        unreachable!("mires-js host markers are only meaningful to rustc_codegen_js")
    }
);
marker!(
    host_strictly_equals(value: JsValue, other: JsValue) -> bool,
    "rcgjs.host.stricteq",
    {
        let _ = (value, other);
        unreachable!("mires-js host markers are only meaningful to rustc_codegen_js")
    }
);
marker!(
    host_is_boolean(value: JsValue) -> bool,
    "rcgjs.host.isboolean",
    {
        let _ = value;
        unreachable!("mires-js host markers are only meaningful to rustc_codegen_js")
    }
);
marker!(
    host_is_number(value: JsValue) -> bool,
    "rcgjs.host.isnumber",
    {
        let _ = value;
        unreachable!("mires-js host markers are only meaningful to rustc_codegen_js")
    }
);
marker!(
    host_is_string(value: JsValue) -> bool,
    "rcgjs.host.isstring",
    {
        let _ = value;
        unreachable!("mires-js host markers are only meaningful to rustc_codegen_js")
    }
);
marker!(
    host_is_function(value: JsValue) -> bool,
    "rcgjs.host.isfunction",
    {
        let _ = value;
        unreachable!("mires-js host markers are only meaningful to rustc_codegen_js")
    }
);
marker!(
    host_is_object(value: JsValue) -> bool,
    "rcgjs.host.isobject",
    {
        let _ = value;
        unreachable!("mires-js host markers are only meaningful to rustc_codegen_js")
    }
);
marker!(
    host_is_error(value: JsValue) -> bool,
    "rcgjs.host.iserror",
    {
        let _ = value;
        unreachable!("mires-js host markers are only meaningful to rustc_codegen_js")
    }
);
marker!(
    host_is_bigint(value: JsValue) -> bool,
    "rcgjs.host.isbigint",
    {
        let _ = value;
        unreachable!("mires-js host markers are only meaningful to rustc_codegen_js")
    }
);
marker!(
    host_is_integer(value: JsValue) -> bool,
    "rcgjs.host.isinteger",
    {
        let _ = value;
        unreachable!("mires-js host markers are only meaningful to rustc_codegen_js")
    }
);
marker!(
    host_bigint_range(value: JsValue, min: JsValue, max: JsValue) -> bool,
    "rcgjs.host.bigintrange",
    {
        let _ = (value, min, max);
        unreachable!("mires-js host markers are only meaningful to rustc_codegen_js")
    }
);
marker!(host_bad_read() -> !, "rcgjs.host.badread", {
    unreachable!("mires-js host markers are only meaningful to rustc_codegen_js")
});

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

#[cfg_attr(
    mires,
    allow(
        unsafe_code,
        reason = "host marker link_section lowered by rustc_codegen_js"
    )
)]
#[cfg_attr(mires, unsafe(link_section = "rcgjs.host.callback0"))]
#[inline(never)]
fn host_callback0<F>(f: F) -> JsValue
where
    F: Fn() -> JsValue,
{
    let result = f();
    core::mem::forget(f);
    result
}

#[cfg_attr(
    mires,
    allow(
        unsafe_code,
        reason = "host marker link_section lowered by rustc_codegen_js"
    )
)]
#[cfg_attr(mires, unsafe(link_section = "rcgjs.host.callback1"))]
#[inline(never)]
fn host_callback1<F>(f: F) -> JsValue
where
    F: Fn(JsValue) -> JsValue,
{
    let result = f(JsValue::undefined());
    core::mem::forget(f);
    result
}

#[cfg_attr(
    mires,
    allow(
        unsafe_code,
        reason = "host marker link_section lowered by rustc_codegen_js"
    )
)]
#[cfg_attr(mires, unsafe(link_section = "rcgjs.host.callback2"))]
#[inline(never)]
fn host_callback2<F>(f: F) -> JsValue
where
    F: Fn(JsValue, JsValue) -> JsValue,
{
    let result = f(JsValue::undefined(), JsValue::undefined());
    core::mem::forget(f);
    result
}

#[cfg_attr(
    mires,
    allow(
        unsafe_code,
        reason = "host marker link_section lowered by rustc_codegen_js"
    )
)]
#[cfg_attr(mires, unsafe(link_section = "rcgjs.host.callback3"))]
#[inline(never)]
fn host_callback3<F>(f: F) -> JsValue
where
    F: Fn(JsValue, JsValue, JsValue) -> JsValue,
{
    let result = f(
        JsValue::undefined(),
        JsValue::undefined(),
        JsValue::undefined(),
    );
    core::mem::forget(f);
    result
}

#[cfg_attr(
    mires,
    allow(
        unsafe_code,
        reason = "host marker link_section lowered by rustc_codegen_js"
    )
)]
#[cfg_attr(mires, unsafe(link_section = "rcgjs.host.callback4"))]
#[inline(never)]
fn host_callback4<F>(f: F) -> JsValue
where
    F: Fn(JsValue, JsValue, JsValue, JsValue) -> JsValue,
{
    let result = f(
        JsValue::undefined(),
        JsValue::undefined(),
        JsValue::undefined(),
        JsValue::undefined(),
    );
    core::mem::forget(f);
    result
}

#[cfg_attr(
    mires,
    allow(
        unsafe_code,
        reason = "host marker link_section lowered by rustc_codegen_js"
    )
)]
#[cfg_attr(mires, unsafe(link_section = "rcgjs.host.invoke"))]
#[inline(never)]
fn host_invoke(function: JsValue, this: JsValue, arguments: &[JsValue]) -> JsValue {
    let _ = (function, this, arguments);
    unreachable!("mires-js host markers are only meaningful to rustc_codegen_js")
}

#[cfg_attr(
    mires,
    allow(
        unsafe_code,
        reason = "host marker link_section lowered by rustc_codegen_js"
    )
)]
#[cfg_attr(mires, unsafe(link_section = "rcgjs.host.construct"))]
#[inline(never)]
fn host_construct(constructor: JsValue, arguments: &[JsValue]) -> JsValue {
    let _ = (constructor, arguments);
    unreachable!("mires-js host markers are only meaningful to rustc_codegen_js")
}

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

marker!(host_throw(value: JsValue) -> !, "rcgjs.host.throw", {
    let _ = value;
    unreachable!("mires-js host markers are only meaningful to rustc_codegen_js")
});

marker!(host_abort(message: &str) -> !, "rcgjs.host.abort", {
    let _ = message;
    unreachable!("mires-js host markers are only meaningful to rustc_codegen_js")
});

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
}
