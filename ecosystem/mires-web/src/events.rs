//! DOM Event types and removable event listener handles.

use alloc::string::{String, ToString};
use mires::{js_bindings, DisposableCallback, JsFn, JsValue};

use crate::canvas::HtmlCanvasElement;
use crate::dom::{
    Comment, Document, Element, HtmlFormElement, HtmlInputElement, HtmlSelectElement,
    HtmlTextAreaElement, Node, Text,
};
use crate::window::Window;

/// Browser objects capable of receiving DOM event listeners (`addEventListener` /
/// `removeEventListener`).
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
    HtmlInputElement,
    HtmlTextAreaElement,
    HtmlSelectElement,
    HtmlFormElement,
    HtmlCanvasElement,
);

js_bindings! {
    /// An opaque browser DOM `Event` handle.
    ///
    /// Includes convenient direct accessors for common mouse, pointer, keyboard, and input fields,
    /// plus checked downcasts into [`MouseEvent`], [`PointerEvent`], [`KeyboardEvent`], and
    /// [`InputEvent`].
    pub type Event;

    /// An opaque browser `MouseEvent` handle.
    #[js(extends = Event)]
    pub type MouseEvent;

    /// An opaque browser `PointerEvent` handle.
    #[js(extends(MouseEvent, Event))]
    pub type PointerEvent;

    /// An opaque browser `KeyboardEvent` handle.
    #[js(extends = Event)]
    pub type KeyboardEvent;

    /// An opaque browser `InputEvent` handle.
    #[js(extends = Event)]
    pub type InputEvent;

    #[js(rename_all = "camelCase")]
    impl Event {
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

        /// Returns `event.target` as an [`Element`], if non-null.
        #[must_use]
        #[js(getter, nullable)]
        pub fn target(self) -> Option<Element>;

        /// Returns `event.currentTarget` as an [`Element`], if non-null.
        #[must_use]
        #[js(getter, nullable)]
        pub fn current_target(self) -> Option<Element>;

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

    #[js(method = "addEventListener")]
    fn target_add_event_listener(target: JsValue, event_type: &str, listener: JsFn<(Event,), ()>);

    #[js(method = "removeEventListener")]
    fn target_remove_event_listener(target: JsValue, event_type: &str, listener: JsFn<(Event,), ()>);

    #[js(global, get = "globalThis")]
    fn global_this() -> JsValue;

    #[js(index, nullable)]
    fn global_ctor(global: JsValue, name: &str) -> Option<JsValue>;

    #[js(get = "prototype", nullable)]
    fn ctor_prototype(ctor: JsValue) -> Option<JsValue>;

    #[js(method = "isPrototypeOf")]
    fn is_prototype_of(proto: JsValue, candidate: JsValue) -> bool;
}

fn is_instance_of(value: JsValue, ctor_name: &str) -> bool {
    let Some(ctor) = global_ctor(global_this(), ctor_name) else {
        return false;
    };
    let Some(proto) = ctor_prototype(ctor) else {
        return false;
    };
    is_prototype_of(proto, value)
}

struct DisposableListenerGuard {
    target: JsValue,
    event_type: String,
    disposable: DisposableCallback<(Event,), ()>,
}

impl Drop for DisposableListenerGuard {
    fn drop(&mut self) {
        target_remove_event_listener(self.target, &self.event_type, self.disposable.as_fn());
    }
}

enum ListenerInner {
    Unmanaged {
        target: JsValue,
        event_type: String,
        callback: JsFn<(Event,), ()>,
    },
    Disposable(DisposableListenerGuard),
}

/// Handle returned when attaching a DOM event listener via `.on(...)`, allowing explicit removal.
///
/// `EventListener` is uniquely owned (non-`Clone`). Listeners created with
/// [`EventListener::attach_disposable`] automatically detach and deterministically dispose their
/// Rust closure captures when [`remove`](Self::remove) is called or when the handle is dropped.
#[must_use = "store the EventListener handle or call `.remove()` (disposable listeners detach immediately on drop)"]
pub struct EventListener {
    inner: ListenerInner,
}

impl EventListener {
    pub(crate) fn attach(
        target: impl EventTarget,
        event_type: &str,
        callback: JsFn<(Event,), ()>,
    ) -> Self {
        let target = target.as_event_target();
        target_add_event_listener(target, event_type, callback);
        Self {
            inner: ListenerInner::Unmanaged {
                target,
                event_type: event_type.to_string(),
                callback,
            },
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
        let disposable = JsFn::<(Event,), ()>::new_disposable_mut(handler);
        target_add_event_listener(target, event_type, disposable.as_fn());
        Self {
            inner: ListenerInner::Disposable(DisposableListenerGuard {
                target,
                event_type: event_type.to_string(),
                disposable,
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
                    target_remove_event_listener(self.target, self.event_type, self.callback);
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
        match &self.inner {
            ListenerInner::Unmanaged { callback, .. } => *callback,
            ListenerInner::Disposable(guard) => guard.disposable.as_fn(),
        }
    }

    /// Detaches ownership of this handle without removing the listener, keeping it attached
    /// for the lifetime of the page.
    pub fn forget(self) {
        core::mem::forget(self);
    }

    /// Removes this listener from its target (`target.removeEventListener(type, listener)`),
    /// disposing its closure captures if attached via [`attach_disposable`](Self::attach_disposable).
    pub fn remove(self) {
        match self.inner {
            ListenerInner::Unmanaged {
                target,
                event_type,
                callback,
            } => {
                target_remove_event_listener(target, &event_type, callback);
            }
            ListenerInner::Disposable(guard) => {
                drop(guard);
            }
        }
    }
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

impl Event {
    /// Returns the event name (`event.type`), such as `"click"` or `"input"`.
    #[must_use]
    pub fn event_type(self) -> String {
        self.raw_type().to_string()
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

#[cfg(test)]
#[forbid(unsafe_code)]
mod tests {
    use super::{on_scoped, Event, EventListener, EventTarget};
    use crate::dom::{Document, Element, Node};
    use crate::window::Window;

    #[test]
    fn event_listener_disposable_and_scoped_apis_compile_under_forbid_unsafe() {
        fn assert_event_target<T: EventTarget>() {}
        assert_event_target::<Window>();
        assert_event_target::<Document>();
        assert_event_target::<Element>();
        assert_event_target::<Node>();

        fn check_all(win: Window, doc: Document, el: Element, node: Node) {
            let mut count = 0_usize;
            let listener = EventListener::attach_disposable(el, "click", move |_ev: Event| {
                count += 1;
                let _ = count;
            });
            let _cb = listener.callback();
            listener.remove();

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
