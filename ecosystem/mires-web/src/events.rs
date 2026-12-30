//! DOM Event types, options builders, event dispatch, and RAII event listener handles.

use alloc::string::{String, ToString};
use mires::{
    js_bindings, marshal_from_js, marshal_to_js, DisposableCallback, JsError, JsFn, JsObject,
    JsValue,
};

use crate::abort::AbortSignal;
use crate::canvas::HtmlCanvasElement;
use crate::dom::{
    Comment, Document, Element, HtmlFormElement, HtmlInputElement, HtmlSelectElement,
    HtmlTextAreaElement, Node, SvgElement, Text,
};
use crate::websocket::MessageEvent;
use crate::window::Window;

/// Browser objects capable of receiving and dispatching DOM events (`addEventListener` /
/// `removeEventListener` / `dispatchEvent`).
pub trait EventTarget: Copy {
    /// Returns this event target erased as a [`JsValue`].
    fn as_event_target(self) -> JsValue;
}

macro_rules! impl_event_target {
    ($($ty:ty),* $(,)?) => {
        $(
            impl EventTarget for $ty {
                #[inline]
                fn as_event_target(self) -> JsValue {
                    self.as_value()
                }
            }
        )*
    };
}

impl_event_target!(
    Window,
    Document,
    Node,
    Text,
    Comment,
    Element,
    SvgElement,
    HtmlInputElement,
    HtmlTextAreaElement,
    HtmlSelectElement,
    HtmlFormElement,
    HtmlCanvasElement,
);

js_bindings! {
    /// An opaque browser DOM `Event` handle.
    ///
    /// Includes direct accessors for common mouse, pointer, keyboard, and input fields, plus
    /// checked downcasts into [`MouseEvent`], [`PointerEvent`], [`KeyboardEvent`],
    /// [`InputEvent`], [`FocusEvent`], [`WheelEvent`], [`DragEvent`], [`TouchEvent`],
    /// [`CustomEvent`], and [`MessageEvent`].
    #[js(ts = "Event")]
    pub type Event;

    /// An opaque browser `MouseEvent` handle.
    #[js(ts = "MouseEvent", extends = Event)]
    pub type MouseEvent;

    /// An opaque browser `PointerEvent` handle.
    #[js(ts = "PointerEvent", extends(MouseEvent, Event))]
    pub type PointerEvent;

    /// An opaque browser `KeyboardEvent` handle.
    #[js(ts = "KeyboardEvent", extends = Event)]
    pub type KeyboardEvent;

    /// An opaque browser `InputEvent` handle.
    #[js(ts = "InputEvent", extends = Event)]
    pub type InputEvent;

    /// An opaque browser `FocusEvent` handle.
    #[js(ts = "FocusEvent", extends = Event)]
    pub type FocusEvent;

    /// An opaque browser `WheelEvent` handle.
    #[js(ts = "WheelEvent", extends(MouseEvent, Event))]
    pub type WheelEvent;

    /// An opaque browser `DragEvent` handle.
    #[js(ts = "DragEvent", extends(MouseEvent, Event))]
    pub type DragEvent;

    /// An opaque browser `Touch` contact point handle.
    #[js(ts = "Touch")]
    pub type Touch;

    /// An opaque browser `TouchList` handle.
    #[js(ts = "TouchList")]
    pub type TouchList;

    /// An opaque browser `TouchEvent` handle.
    #[js(ts = "TouchEvent", extends = Event)]
    pub type TouchEvent;

    /// An opaque browser `CustomEvent` handle.
    #[js(ts = "CustomEvent", extends = Event)]
    pub type CustomEvent;

    #[js(rename_all = "camelCase")]
    impl Event {
        /// Creates a new `Event` (`new Event(eventType)`).
        #[must_use]
        #[js(constructor)]
        pub fn new(event_type: &str) -> Self;

        #[js(getter = "type")]
        fn raw_type(self) -> &'static str;

        /// Calls `event.preventDefault()`.
        pub fn prevent_default(self);

        /// Calls `event.stopPropagation()`.
        pub fn stop_propagation(self);

        /// Calls `event.stopImmediatePropagation()`.
        pub fn stop_immediate_propagation(self);

        /// Returns `event.defaultPrevented`.
        #[must_use]
        #[js(getter)]
        pub fn default_prevented(self) -> bool;

        /// Returns `event.bubbles`.
        #[must_use]
        #[js(getter)]
        pub fn bubbles(self) -> bool;

        /// Returns `event.cancelable`.
        #[must_use]
        #[js(getter)]
        pub fn cancelable(self) -> bool;

        /// Returns `event.timeStamp` in milliseconds.
        #[must_use]
        #[js(getter)]
        pub fn time_stamp(self) -> f64;

        /// Returns raw `event.target` (`Window`, `Document`, `Element`, `Text`, etc.), if non-null.
        #[must_use]
        #[js(getter = "target", nullable)]
        pub fn target_raw(self) -> Option<JsValue>;

        /// Returns raw `event.currentTarget`, if non-null.
        #[must_use]
        #[js(getter = "currentTarget", nullable)]
        pub fn current_target_raw(self) -> Option<JsValue>;

        #[js(getter = "target.value", nullable)]
        fn raw_target_value(self) -> Option<&'static str>;

        #[js(getter = "target.checked", nullable)]
        fn raw_target_checked(self) -> Option<bool>;

        /// Reads `event.clientX` (mouse/pointer events).
        #[must_use]
        #[js(getter)]
        pub fn client_x(self) -> f64;

        /// Reads `event.clientY` (mouse/pointer events).
        #[must_use]
        #[js(getter)]
        pub fn client_y(self) -> f64;

        /// Reads `event.pageX` (mouse/pointer events).
        #[must_use]
        #[js(getter)]
        pub fn page_x(self) -> f64;

        /// Reads `event.pageY` (mouse/pointer events).
        #[must_use]
        #[js(getter)]
        pub fn page_y(self) -> f64;

        /// Reads `event.offsetX` (mouse/pointer events).
        #[must_use]
        #[js(getter)]
        pub fn offset_x(self) -> f64;

        /// Reads `event.offsetY` (mouse/pointer events).
        #[must_use]
        #[js(getter)]
        pub fn offset_y(self) -> f64;

        /// Reads `event.button` (0 = primary/left, 1 = middle, 2 = secondary/right).
        #[must_use]
        #[js(getter)]
        pub fn button(self) -> i32;

        /// Reads `event.buttons` bitmask.
        #[must_use]
        #[js(getter)]
        pub fn buttons(self) -> i32;

        #[js(getter = "key", nullable)]
        fn raw_key(self) -> Option<&'static str>;

        #[js(getter = "code", nullable)]
        fn raw_code(self) -> Option<&'static str>;

        /// Reads `event.repeat` (keyboard events).
        #[must_use]
        #[js(getter)]
        pub fn repeat(self) -> bool;

        /// Reads `event.altKey`.
        #[must_use]
        #[js(getter)]
        pub fn alt_key(self) -> bool;

        /// Reads `event.ctrlKey`.
        #[must_use]
        #[js(getter)]
        pub fn ctrl_key(self) -> bool;

        /// Reads `event.metaKey`.
        #[must_use]
        #[js(getter)]
        pub fn meta_key(self) -> bool;

        /// Reads `event.shiftKey`.
        #[must_use]
        #[js(getter)]
        pub fn shift_key(self) -> bool;
    }

    #[js(rename_all = "camelCase")]
    impl PointerEvent {
        /// Reads `event.pointerId`.
        #[must_use]
        #[js(getter)]
        pub fn pointer_id(self) -> i32;

        #[js(getter = "pointerType", nullable)]
        fn raw_pointer_type(self) -> Option<&'static str>;

        /// Reads `event.pressure` (`0.0..=1.0`).
        #[must_use]
        #[js(getter)]
        pub fn pressure(self) -> f64;

        /// Reads `event.isPrimary`.
        #[must_use]
        #[js(getter)]
        pub fn is_primary(self) -> bool;
    }

    #[js(rename_all = "camelCase")]
    impl InputEvent {
        #[js(getter = "data", nullable)]
        fn raw_data(self) -> Option<&'static str>;

        #[js(getter = "inputType", nullable)]
        fn raw_input_type(self) -> Option<&'static str>;

        /// Reads `event.isComposing`.
        #[must_use]
        #[js(getter)]
        pub fn is_composing(self) -> bool;
    }

    #[js(rename_all = "camelCase")]
    impl FocusEvent {
        /// Returns raw `event.relatedTarget`, if non-null.
        #[must_use]
        #[js(getter = "relatedTarget", nullable)]
        pub fn related_target_raw(self) -> Option<JsValue>;
    }

    #[js(rename_all = "camelCase")]
    impl WheelEvent {
        /// Reads horizontal scroll amount (`event.deltaX`).
        #[must_use]
        #[js(getter)]
        pub fn delta_x(self) -> f64;

        /// Reads vertical scroll amount (`event.deltaY`).
        #[must_use]
        #[js(getter)]
        pub fn delta_y(self) -> f64;

        /// Reads z-axis scroll amount (`event.deltaZ`).
        #[must_use]
        #[js(getter)]
        pub fn delta_z(self) -> f64;

        /// Reads scroll delta unit (`0` = pixels, `1` = lines, `2` = pages, `event.deltaMode`).
        #[must_use]
        #[js(getter)]
        pub fn delta_mode(self) -> u32;
    }

    #[js(rename_all = "camelCase")]
    impl DragEvent {
        /// Returns the raw `DataTransfer` object (`event.dataTransfer`), if present.
        #[must_use]
        #[js(getter, nullable)]
        pub fn data_transfer(self) -> Option<JsValue>;
    }

    #[js(rename_all = "camelCase")]
    impl Touch {
        /// Unique identifier for this touch contact (`touch.identifier`).
        #[must_use]
        #[js(getter)]
        pub fn identifier(self) -> i32;

        #[must_use]
        #[js(getter)]
        pub fn client_x(self) -> f64;

        #[must_use]
        #[js(getter)]
        pub fn client_y(self) -> f64;

        #[must_use]
        #[js(getter)]
        pub fn page_x(self) -> f64;

        #[must_use]
        #[js(getter)]
        pub fn page_y(self) -> f64;

        #[must_use]
        #[js(getter)]
        pub fn screen_x(self) -> f64;

        #[must_use]
        #[js(getter)]
        pub fn screen_y(self) -> f64;

        /// Returns raw `touch.target`, if non-null.
        #[must_use]
        #[js(getter = "target", nullable)]
        pub fn target_raw(self) -> Option<JsValue>;
    }

    impl TouchList {
        /// Returns the number of touch points (`touchList.length`).
        #[must_use]
        #[js(getter = "length")]
        pub fn len(self) -> usize;

        /// Returns the [`Touch`] at `index`, if in bounds (`touchList.item(index)`).
        #[must_use]
        #[js(method = "item", nullable)]
        pub fn get(self, index: usize) -> Option<Touch>;
    }

    #[js(rename_all = "camelCase")]
    impl TouchEvent {
        /// All currently active touch points (`event.touches`).
        #[must_use]
        #[js(getter)]
        pub fn touches(self) -> TouchList;

        /// Touch points started on the current target (`event.targetTouches`).
        #[must_use]
        #[js(getter)]
        pub fn target_touches(self) -> TouchList;

        /// Touch points changed since the previous event (`event.changedTouches`).
        #[must_use]
        #[js(getter)]
        pub fn changed_touches(self) -> TouchList;
    }

    #[js(rename_all = "camelCase")]
    impl CustomEvent {
        /// Creates a `CustomEvent` with no detail payload (`new CustomEvent(eventType)`).
        #[must_use]
        #[js(constructor)]
        pub fn new(event_type: &str) -> Self;

        #[js(constructor)]
        fn raw_with_init(event_type: &str, init: JsValue) -> Self;

        /// Returns the custom payload attached to this event (`event.detail`).
        #[must_use]
        #[js(getter)]
        pub fn detail(self) -> JsValue;
    }

    #[js(method = "addEventListener")]
    fn target_add_event_listener(target: JsValue, event_type: &str, listener: JsFn<(Event,), ()>);

    #[js(method = "addEventListener")]
    fn target_add_event_listener_opts(
        target: JsValue,
        event_type: &str,
        listener: JsFn<(Event,), ()>,
        options: JsValue,
    );

    #[js(method = "removeEventListener")]
    fn target_remove_event_listener(
        target: JsValue,
        event_type: &str,
        listener: JsFn<(Event,), ()>,
        capture: bool,
    );

    #[js(method = "dispatchEvent")]
    fn target_dispatch_event(target: JsValue, event: Event) -> bool;

    #[js(global, get = "globalThis")]
    fn global_this() -> JsValue;

    #[js(index, nullable)]
    fn global_ctor(global: JsValue, name: &str) -> Option<JsValue>;

    #[js(get = "prototype", nullable)]
    fn ctor_prototype(ctor: JsValue) -> Option<JsValue>;

    #[js(method = "isPrototypeOf")]
    fn is_prototype_of(proto: JsValue, candidate: JsValue) -> bool;
}

pub(crate) fn is_instance_of(value: JsValue, ctor_name: &str) -> bool {
    let Some(ctor) = global_ctor(global_this(), ctor_name) else {
        return false;
    };
    let Some(proto) = ctor_prototype(ctor) else {
        return false;
    };
    is_prototype_of(proto, value)
}

/// Options builder for [`on_with_options`] and [`EventListener::attach_with_options`]
/// (`addEventListener(type, listener, options)`).
#[derive(Clone, Default)]
pub struct EventListenerOptions {
    capture: bool,
    once: bool,
    passive: Option<bool>,
    signal: Option<AbortSignal>,
}

impl EventListenerOptions {
    /// Creates default listener options (`capture: false`, `once: false`, browser default `passive`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            capture: false,
            once: false,
            passive: None,
            signal: None,
        }
    }

    /// Dispatches the listener during the capture phase instead of the bubble phase.
    #[must_use]
    pub const fn capture(mut self, capture: bool) -> Self {
        self.capture = capture;
        self
    }

    /// Automatically removes the listener after it fires once.
    #[must_use]
    pub const fn once(mut self, once: bool) -> Self {
        self.once = once;
        self
    }

    /// Declares whether the listener will never call `event.preventDefault()`.
    #[must_use]
    pub const fn passive(mut self, passive: bool) -> Self {
        self.passive = Some(passive);
        self
    }

    /// Removes the listener automatically when `signal` aborts.
    #[must_use]
    pub fn signal(mut self, signal: &AbortSignal) -> Self {
        self.signal = Some(*signal);
        self
    }

    /// Returns whether capture phase is enabled.
    #[must_use]
    pub const fn is_capture(&self) -> bool {
        self.capture
    }

    /// Returns whether `once` is enabled.
    #[must_use]
    pub const fn is_once(&self) -> bool {
        self.once
    }

    /// Returns the explicit `passive` setting, if configured.
    #[must_use]
    pub const fn is_passive(&self) -> Option<bool> {
        self.passive
    }

    /// Returns whether an [`AbortSignal`] has been attached.
    #[must_use]
    pub const fn has_signal(&self) -> bool {
        self.signal.is_some()
    }

    fn into_js_object(self) -> JsValue {
        let obj = JsObject::new();
        if self.capture {
            let _ = obj.set("capture", true);
        }
        if self.once {
            let _ = obj.set("once", true);
        }
        if let Some(passive) = self.passive {
            let _ = obj.set("passive", passive);
        }
        if let Some(signal) = self.signal {
            let _ = obj.set("signal", signal);
        }
        obj.as_value()
    }
}

/// Initialization options for [`CustomEvent::with_init`].
#[derive(Clone, Default)]
pub struct CustomEventInit {
    detail: Option<JsValue>,
    bubbles: bool,
    cancelable: bool,
    composed: bool,
}

impl CustomEventInit {
    /// Creates default `CustomEventInit` options.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            detail: None,
            bubbles: false,
            cancelable: false,
            composed: false,
        }
    }

    /// Sets `event.detail` from any JavaScript value.
    #[must_use]
    pub fn detail(mut self, detail: impl Into<JsValue>) -> Self {
        self.detail = Some(detail.into());
        self
    }

    /// Sets whether the event bubbles up the DOM tree (`bubbles`).
    #[must_use]
    pub const fn bubbles(mut self, bubbles: bool) -> Self {
        self.bubbles = bubbles;
        self
    }

    /// Sets whether `preventDefault()` can cancel the event (`cancelable`).
    #[must_use]
    pub const fn cancelable(mut self, cancelable: bool) -> Self {
        self.cancelable = cancelable;
        self
    }

    /// Sets whether the event crosses shadow DOM boundaries (`composed`).
    #[must_use]
    pub const fn composed(mut self, composed: bool) -> Self {
        self.composed = composed;
        self
    }

    fn into_js_object(self) -> JsValue {
        let obj = JsObject::new();
        if let Some(detail) = self.detail {
            let _ = obj.set("detail", detail);
        }
        if self.bubbles {
            let _ = obj.set("bubbles", true);
        }
        if self.cancelable {
            let _ = obj.set("cancelable", true);
        }
        if self.composed {
            let _ = obj.set("composed", true);
        }
        obj.as_value()
    }
}

enum ListenerCallback {
    Unmanaged(JsFn<(Event,), ()>),
    Disposable(DisposableCallback<(Event,), ()>),
}

impl ListenerCallback {
    fn as_fn(&self) -> JsFn<(Event,), ()> {
        match self {
            Self::Unmanaged(cb) => *cb,
            Self::Disposable(disposable) => disposable.as_fn(),
        }
    }
}

/// Wraps a DOM event handler in a disposable callback only when `F` has Rust drop glue;
/// drop-free closures use plain [`JsFn::new_mut`] (preserving `FnMut` state, re-entrancy guards,
/// and `removeEventListener` on drop while avoiding `FinalizationRegistry` and `.dispose`
/// allocations).
#[inline(always)]
fn wrap_listener_handler<F: FnMut(Event) + 'static>(handler: F) -> ListenerCallback {
    if core::mem::needs_drop::<F>() {
        ListenerCallback::Disposable(JsFn::<(Event,), ()>::new_disposable_mut(handler))
    } else {
        ListenerCallback::Unmanaged(JsFn::<(Event,), ()>::new_mut(handler))
    }
}

struct ActiveListener {
    target: JsValue,
    event_type: String,
    capture: bool,
    callback: ListenerCallback,
}

/// RAII handle returned when attaching a DOM event listener.
///
/// `EventListener` is uniquely owned (non-`Copy`, non-`Clone`). Dropping an `EventListener`
/// consistently invokes `removeEventListener(type, listener, capture)` — and disposes captured
/// Rust closures for listeners created via [`attach_disposable`](Self::attach_disposable) or
/// [`attach_with_options`](Self::attach_with_options). Call [`forget`](Self::forget) to keep the
/// listener attached for the lifetime of the page.
///
/// ```compile_fail
/// use mires_web::EventListener;
///
/// fn cannot_double_remove(listener: EventListener) {
///     listener.remove();
///     listener.remove();
/// }
/// ```
#[must_use = "dropping EventListener immediately removes the listener; keep it alive or call `.forget()`"]
pub struct EventListener {
    active: Option<ActiveListener>,
}

impl EventListener {
    /// Attaches a pre-built typed [`JsFn`] DOM event listener that is removed automatically on
    /// drop or [`remove`](Self::remove) unless [`forget`](Self::forget) is called.
    pub fn attach(
        target: impl EventTarget,
        event_type: &str,
        callback: JsFn<(Event,), ()>,
    ) -> Self {
        let target = target.as_event_target();
        target_add_event_listener(target, event_type, callback);
        Self {
            active: Some(ActiveListener {
                target,
                event_type: event_type.to_string(),
                capture: false,
                callback: ListenerCallback::Unmanaged(callback),
            }),
        }
    }

    /// Attaches a pre-built typed [`JsFn`] listener with [`EventListenerOptions`].
    pub fn attach_fn_with_options(
        target: impl EventTarget,
        event_type: &str,
        options: EventListenerOptions,
        callback: JsFn<(Event,), ()>,
    ) -> Self {
        let target = target.as_event_target();
        let capture = options.capture;
        target_add_event_listener_opts(target, event_type, callback, options.into_js_object());
        Self {
            active: Some(ActiveListener {
                target,
                event_type: event_type.to_string(),
                capture,
                callback: ListenerCallback::Unmanaged(callback),
            }),
        }
    }

    /// Attaches a DOM event listener backed by a disposable JavaScript callback whose captured
    /// Rust closure is deterministically released when [`remove`](Self::remove) is called or when
    /// the handle is dropped.
    pub fn attach_disposable(
        target: impl EventTarget,
        event_type: &str,
        handler: impl FnMut(Event) + 'static,
    ) -> Self {
        let target = target.as_event_target();
        let callback = wrap_listener_handler(handler);
        target_add_event_listener(target, event_type, callback.as_fn());
        Self {
            active: Some(ActiveListener {
                target,
                event_type: event_type.to_string(),
                capture: false,
                callback,
            }),
        }
    }

    /// Attaches a disposable DOM event listener with explicit [`EventListenerOptions`]
    /// (`capture`, `once`, `passive`, `signal`).
    pub fn attach_with_options(
        target: impl EventTarget,
        event_type: &str,
        options: EventListenerOptions,
        handler: impl FnMut(Event) + 'static,
    ) -> Self {
        let target = target.as_event_target();
        let capture = options.capture;
        let callback = wrap_listener_handler(handler);
        target_add_event_listener_opts(
            target,
            event_type,
            callback.as_fn(),
            options.into_js_object(),
        );
        Self {
            active: Some(ActiveListener {
                target,
                event_type: event_type.to_string(),
                capture,
                callback,
            }),
        }
    }

    /// Attaches a non-`'static` DOM event listener for the synchronous duration of `scope`,
    /// removing it automatically before returning or unwinding.
    pub fn on_scoped<Out>(
        target: impl EventTarget,
        event_type: &str,
        handler: impl FnMut(Event),
        scope: impl FnOnce() -> Out,
    ) -> Out {
        let target = target.as_event_target();
        JsFn::<(Event,), ()>::with_scoped_mut(handler, |callback| {
            struct RemoveOnDrop<'a> {
                target: JsValue,
                event_type: &'a str,
                callback: JsFn<(Event,), ()>,
            }
            impl Drop for RemoveOnDrop<'_> {
                fn drop(&mut self) {
                    target_remove_event_listener(
                        self.target,
                        self.event_type,
                        self.callback,
                        false,
                    );
                }
            }
            target_add_event_listener(target, event_type, callback);
            let _guard = RemoveOnDrop {
                target,
                event_type,
                callback,
            };
            scope()
        })
    }

    /// Returns the underlying typed JavaScript listener callback.
    #[must_use]
    pub fn callback(&self) -> JsFn<(Event,), ()> {
        self.active
            .as_ref()
            .expect("invariant: EventListener is active while borrowed")
            .callback
            .as_fn()
    }

    /// Detaches ownership of this handle without removing the listener, keeping it attached
    /// for the lifetime of the page.
    pub fn forget(mut self) {
        if let Some(active) = self.active.take() {
            if let ListenerCallback::Disposable(disposable) = active.callback {
                let _ = disposable.forget();
            }
        }
    }

    /// Removes this listener from its target (`target.removeEventListener(type, listener, capture)`),
    /// disposing its closure captures if attached via [`attach_disposable`](Self::attach_disposable)
    /// or [`attach_with_options`](Self::attach_with_options).
    pub fn remove(self) {
        drop(self);
    }
}

impl Drop for EventListener {
    fn drop(&mut self) {
        if let Some(active) = self.active.take() {
            target_remove_event_listener(
                active.target,
                &active.event_type,
                active.callback.as_fn(),
                active.capture,
            );
        }
    }
}

/// Attaches a disposable DOM event listener with [`EventListenerOptions`] (`capture`, `once`,
/// `passive`, `signal`).
pub fn on_with_options(
    target: impl EventTarget,
    event_type: &str,
    options: EventListenerOptions,
    handler: impl FnMut(Event) + 'static,
) -> EventListener {
    EventListener::attach_with_options(target, event_type, options, handler)
}

/// Attaches a non-`'static` DOM event listener for the synchronous duration of `scope`, removing it
/// automatically before returning or unwinding.
pub fn on_scoped<Out>(
    target: impl EventTarget,
    event_type: &str,
    handler: impl FnMut(Event),
    scope: impl FnOnce() -> Out,
) -> Out {
    EventListener::on_scoped(target, event_type, handler, scope)
}

/// Dispatches `event` synchronously on `target` (`target.dispatchEvent(event)`).
///
/// Returns `false` if the event is cancelable and at least one listener called `preventDefault()`,
/// or `true` otherwise.
pub fn dispatch_event(target: impl EventTarget, event: impl Into<Event>) -> bool {
    target_dispatch_event(target.as_event_target(), event.into())
}

impl Event {
    /// Returns the event name (`event.type`), such as `"click"` or `"input"`.
    #[must_use]
    pub fn event_type(self) -> String {
        self.raw_type().to_string()
    }

    /// Returns `event.target` as an [`Element`] when it is a DOM `Element`, or `None` if null
    /// or another `EventTarget` (such as `Window`, `Document`, `Text`, or `WebSocket`).
    #[must_use]
    pub fn target(self) -> Option<Element> {
        let raw = self.target_raw()?;
        is_instance_of(raw, "Element").then(|| Element::from_value_unchecked(raw))
    }

    /// Returns `event.currentTarget` as an [`Element`] when it is a DOM `Element`, or `None` if
    /// null or another `EventTarget`.
    #[must_use]
    pub fn current_target(self) -> Option<Element> {
        let raw = self.current_target_raw()?;
        is_instance_of(raw, "Element").then(|| Element::from_value_unchecked(raw))
    }

    /// Convenience accessor for `event.target.value`, returning an empty string if absent.
    #[must_use]
    pub fn target_value(self) -> String {
        self.raw_target_value().unwrap_or_default().to_string()
    }

    /// Convenience accessor for `event.target.checked`, returning `false` if absent.
    #[must_use]
    pub fn target_checked(self) -> bool {
        self.raw_target_checked().unwrap_or(false)
    }

    /// Downcasts this event handle to a [`MouseEvent`] if it is an instance of `MouseEvent`.
    #[must_use]
    pub fn as_mouse(self) -> Option<MouseEvent> {
        is_instance_of(self.as_value(), "MouseEvent")
            .then(|| MouseEvent::from_value_unchecked(self.as_value()))
    }

    /// Downcasts this event handle to a [`PointerEvent`] if it is an instance of `PointerEvent`.
    #[must_use]
    pub fn as_pointer(self) -> Option<PointerEvent> {
        is_instance_of(self.as_value(), "PointerEvent")
            .then(|| PointerEvent::from_value_unchecked(self.as_value()))
    }

    /// Downcasts this event handle to a [`KeyboardEvent`] if it is an instance of `KeyboardEvent`.
    #[must_use]
    pub fn as_keyboard(self) -> Option<KeyboardEvent> {
        is_instance_of(self.as_value(), "KeyboardEvent")
            .then(|| KeyboardEvent::from_value_unchecked(self.as_value()))
    }

    /// Downcasts this event handle to an [`InputEvent`] if it is an instance of `InputEvent`.
    #[must_use]
    pub fn as_input(self) -> Option<InputEvent> {
        is_instance_of(self.as_value(), "InputEvent")
            .then(|| InputEvent::from_value_unchecked(self.as_value()))
    }

    /// Downcasts this event handle to a [`FocusEvent`] if it is an instance of `FocusEvent`.
    #[must_use]
    pub fn as_focus(self) -> Option<FocusEvent> {
        is_instance_of(self.as_value(), "FocusEvent")
            .then(|| FocusEvent::from_value_unchecked(self.as_value()))
    }

    /// Downcasts this event handle to a [`WheelEvent`] if it is an instance of `WheelEvent`.
    #[must_use]
    pub fn as_wheel(self) -> Option<WheelEvent> {
        is_instance_of(self.as_value(), "WheelEvent")
            .then(|| WheelEvent::from_value_unchecked(self.as_value()))
    }

    /// Downcasts this event handle to a [`DragEvent`] if it is an instance of `DragEvent`.
    #[must_use]
    pub fn as_drag(self) -> Option<DragEvent> {
        is_instance_of(self.as_value(), "DragEvent")
            .then(|| DragEvent::from_value_unchecked(self.as_value()))
    }

    /// Downcasts this event handle to a [`TouchEvent`] if it is an instance of `TouchEvent`.
    #[must_use]
    pub fn as_touch(self) -> Option<TouchEvent> {
        is_instance_of(self.as_value(), "TouchEvent")
            .then(|| TouchEvent::from_value_unchecked(self.as_value()))
    }

    /// Downcasts this event handle to a [`CustomEvent`] if it is an instance of `CustomEvent`.
    #[must_use]
    pub fn as_custom(self) -> Option<CustomEvent> {
        is_instance_of(self.as_value(), "CustomEvent")
            .then(|| CustomEvent::from_value_unchecked(self.as_value()))
    }

    /// Downcasts this event handle to a [`MessageEvent`] if it is an instance of `MessageEvent`.
    #[must_use]
    pub fn as_message(self) -> Option<MessageEvent> {
        is_instance_of(self.as_value(), "MessageEvent")
            .then(|| MessageEvent::from_value_unchecked(self.as_value()))
    }

    /// Reads `event.key` (keyboard events), returning an empty string if absent.
    #[must_use]
    pub fn key(self) -> String {
        self.raw_key().unwrap_or_default().to_string()
    }

    /// Reads `event.code` (keyboard events), returning an empty string if absent.
    #[must_use]
    pub fn code(self) -> String {
        self.raw_code().unwrap_or_default().to_string()
    }
}

macro_rules! impl_event_subtype {
    ($ty:ident { $($method:ident -> $ret:ty),* $(,)? }) => {
        impl $ty {
            /// Views this event as a base [`Event`].
            #[must_use]
            pub fn as_event(self) -> Event {
                self.into()
            }

            $(
                #[must_use]
                pub fn $method(self) -> $ret {
                    self.as_event().$method()
                }
            )*
        }
    };
}

impl_event_subtype!(MouseEvent {
    client_x -> f64,
    client_y -> f64,
    offset_x -> f64,
    offset_y -> f64,
    button -> i32,
    buttons -> i32,
    alt_key -> bool,
    ctrl_key -> bool,
    meta_key -> bool,
    shift_key -> bool,
});

impl_event_subtype!(KeyboardEvent {
    key -> String,
    code -> String,
    repeat -> bool,
    alt_key -> bool,
    ctrl_key -> bool,
    meta_key -> bool,
    shift_key -> bool,
});

impl_event_subtype!(TouchEvent {
    alt_key -> bool,
    ctrl_key -> bool,
    meta_key -> bool,
    shift_key -> bool,
});

impl PointerEvent {
    /// Views this pointer event as a base [`Event`].
    #[must_use]
    pub fn as_event(self) -> Event {
        self.into()
    }

    /// Views this pointer event as a [`MouseEvent`].
    #[must_use]
    pub fn as_mouse(self) -> MouseEvent {
        self.into()
    }

    /// Reads `event.pointerType` (`"mouse"`, `"pen"`, `"touch"`).
    #[must_use]
    pub fn pointer_type(self) -> String {
        self.raw_pointer_type().unwrap_or_default().to_string()
    }
}

impl InputEvent {
    /// Views this input event as a base [`Event`].
    #[must_use]
    pub fn as_event(self) -> Event {
        self.into()
    }

    /// Reads `event.data`, if present.
    #[must_use]
    pub fn data(self) -> Option<String> {
        self.raw_data().map(str::to_string)
    }

    /// Reads `event.inputType`, if present.
    #[must_use]
    pub fn input_type(self) -> String {
        self.raw_input_type().unwrap_or_default().to_string()
    }
}

impl FocusEvent {
    /// Views this focus event as a base [`Event`].
    #[must_use]
    pub fn as_event(self) -> Event {
        self.into()
    }

    /// Returns `event.relatedTarget` as an [`Element`] if it is an `Element`, or `None`.
    #[must_use]
    pub fn related_target(self) -> Option<Element> {
        let raw = self.related_target_raw()?;
        is_instance_of(raw, "Element").then(|| Element::from_value_unchecked(raw))
    }
}

impl WheelEvent {
    /// Views this wheel event as a base [`Event`].
    #[must_use]
    pub fn as_event(self) -> Event {
        self.into()
    }

    /// Views this wheel event as a [`MouseEvent`].
    #[must_use]
    pub fn as_mouse(self) -> MouseEvent {
        self.into()
    }
}

impl DragEvent {
    /// Views this drag event as a base [`Event`].
    #[must_use]
    pub fn as_event(self) -> Event {
        self.into()
    }

    /// Views this drag event as a [`MouseEvent`].
    #[must_use]
    pub fn as_mouse(self) -> MouseEvent {
        self.into()
    }
}

impl Touch {
    /// Returns `touch.target` as an [`Element`] when it is an `Element`, or `None`.
    #[must_use]
    pub fn target(self) -> Option<Element> {
        let raw = self.target_raw()?;
        is_instance_of(raw, "Element").then(|| Element::from_value_unchecked(raw))
    }
}

/// Owning iterator over the [`Touch`] items in a [`TouchList`].
#[derive(Clone, Copy)]
pub struct TouchListIter {
    list: TouchList,
    front: usize,
    back: usize,
}

impl TouchList {
    /// Returns `true` when there are no active touches.
    #[must_use]
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// Returns an iterator over every [`Touch`] in this list.
    #[must_use]
    pub fn iter(self) -> TouchListIter {
        self.into_iter()
    }
}

impl IntoIterator for TouchList {
    type Item = Touch;
    type IntoIter = TouchListIter;

    fn into_iter(self) -> Self::IntoIter {
        TouchListIter {
            list: self,
            front: 0,
            back: self.len(),
        }
    }
}

impl Iterator for TouchListIter {
    type Item = Touch;

    fn next(&mut self) -> Option<Self::Item> {
        while self.front < self.back {
            let idx = self.front;
            self.front += 1;
            if let Some(touch) = self.list.get(idx) {
                return Some(touch);
            }
        }
        None
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.back.saturating_sub(self.front);
        (rem, Some(rem))
    }
}

impl DoubleEndedIterator for TouchListIter {
    fn next_back(&mut self) -> Option<Self::Item> {
        while self.front < self.back {
            self.back -= 1;
            if let Some(touch) = self.list.get(self.back) {
                return Some(touch);
            }
        }
        None
    }
}

impl ExactSizeIterator for TouchListIter {}
impl core::iter::FusedIterator for TouchListIter {}

impl CustomEvent {
    /// Views this custom event as a base [`Event`].
    #[must_use]
    pub fn as_event(self) -> Event {
        self.into()
    }

    /// Creates a `CustomEvent` carrying `detail` (`new CustomEvent(eventType, { detail })`).
    #[must_use]
    pub fn with_detail(event_type: &str, detail: impl Into<JsValue>) -> Self {
        Self::with_init(event_type, CustomEventInit::new().detail(detail))
    }

    /// Creates a `CustomEvent` carrying a compiler-marshaled Rust payload `detail`
    /// (no `#[derive]` required).
    #[must_use]
    pub fn with_typed_detail<T: ?Sized>(event_type: &str, detail: &T) -> Self {
        Self::with_detail(event_type, marshal_to_js(detail))
    }

    /// Creates a `CustomEvent` with explicit [`CustomEventInit`] options.
    #[must_use]
    pub fn with_init(event_type: &str, init: CustomEventInit) -> Self {
        Self::raw_with_init(event_type, init.into_js_object())
    }

    /// Unmarshals `event.detail` into `T` via compiler-driven [`marshal_from_js`].
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if `detail` does not match `T`.
    pub fn detail_as<T>(self) -> Result<T, JsError> {
        marshal_from_js(self.detail())
    }
}

#[cfg(test)]
#[forbid(unsafe_code)]
mod tests {
    use super::{
        dispatch_event, on_scoped, on_with_options, CustomEvent, CustomEventInit, Event,
        EventListener, EventListenerOptions, EventTarget,
    };
    use crate::abort::AbortSignal;
    use crate::dom::{Document, Element, Node, SvgElement};
    use crate::navigator::MediaQueryList;
    use crate::websocket::WebSocket;
    use crate::window::Window;

    #[test]
    fn event_listener_options_builder_works_on_host() {
        let default_opts = EventListenerOptions::new();
        assert!(!default_opts.is_capture());
        assert!(!default_opts.is_once());
        assert_eq!(default_opts.is_passive(), None);
        assert!(!default_opts.has_signal());

        let sig = AbortSignal::from_value_unchecked(mires::HostHandle::__host_stub(7).as_value());
        let opts = EventListenerOptions::new()
            .capture(true)
            .once(true)
            .passive(false)
            .signal(&sig);
        assert!(opts.is_capture());
        assert!(opts.is_once());
        assert_eq!(opts.is_passive(), Some(false));
        assert!(opts.has_signal());
    }

    #[test]
    fn event_listener_disposable_and_scoped_apis_compile_under_forbid_unsafe() {
        fn assert_event_target<T: EventTarget>() {}
        assert_event_target::<Window>();
        assert_event_target::<Document>();
        assert_event_target::<Element>();
        assert_event_target::<SvgElement>();
        assert_event_target::<Node>();
        assert_event_target::<AbortSignal>();
        assert_event_target::<WebSocket>();
        assert_event_target::<MediaQueryList>();

        fn check_all(win: Window, doc: Document, el: Element, node: Node) {
            let mut count = 0_usize;
            let listener = EventListener::attach_disposable(el, "click", move |_ev: Event| {
                count += 1;
                let _ = count;
            });
            let _cb = listener.callback();
            listener.remove();

            let owned = alloc::string::String::from("captured");
            let drop_listener = EventListener::attach_disposable(el, "click", move |_ev: Event| {
                let _n = owned.len();
            });
            drop_listener.remove();

            let opts = EventListenerOptions::new().capture(true).passive(false);
            let opt_listener = on_with_options(el, "wheel", opts, |_ev: Event| {});
            opt_listener.forget();

            let custom = CustomEvent::with_init(
                "ping",
                CustomEventInit::new().bubbles(true).cancelable(true),
            );
            let _ = dispatch_event(el, custom);
            let _ = dispatch_event(win, Event::new("resize"));

            let mut local_hits = 0_usize;
            let result = on_scoped(
                doc,
                "custom",
                |_ev: Event| {
                    local_hits += 1;
                },
                || 42_usize,
            );
            on_scoped(win, "resize", |_ev: Event| {}, || {});
            on_scoped(node, "custom", |_ev: Event| {}, || {});
            let _ = (local_hits, result);
        }
        let _keep: fn(Window, Document, Element, Node) = check_all;
    }
}
