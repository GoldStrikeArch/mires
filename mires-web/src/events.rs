//! DOM Event types and removable event listener handles.

use alloc::rc::Rc;
use alloc::string::{String, ToString};
use core::cell::Cell;
use mires::{js_bindings, js_opaque, HostHandle, JsFn, JsValue};

use crate::dom::Element;

/// An opaque browser DOM `Event` handle.
///
/// Includes convenient direct accessors for common mouse, pointer, keyboard, and input fields,
/// plus zero-cost views into [`MouseEvent`], [`PointerEvent`], [`KeyboardEvent`], and
/// [`InputEvent`].
#[js_opaque(ts = "Event")]
#[derive(Clone, Copy)]
pub struct Event(pub HostHandle);

/// An opaque browser `MouseEvent` handle.
#[js_opaque(ts = "MouseEvent")]
#[derive(Clone, Copy)]
pub struct MouseEvent(pub HostHandle);

/// An opaque browser `PointerEvent` handle.
#[js_opaque(ts = "PointerEvent")]
#[derive(Clone, Copy)]
pub struct PointerEvent(pub HostHandle);

/// An opaque browser `KeyboardEvent` handle.
#[js_opaque(ts = "KeyboardEvent")]
#[derive(Clone, Copy)]
pub struct KeyboardEvent(pub HostHandle);

/// An opaque browser `InputEvent` handle.
#[js_opaque(ts = "InputEvent")]
#[derive(Clone, Copy)]
pub struct InputEvent(pub HostHandle);

struct DisposableListenerGuard {
    target: JsValue,
    event_type: String,
    callback: JsFn<(Event,), ()>,
    disposed: Cell<bool>,
}

impl DisposableListenerGuard {
    fn dispose_now(&self) {
        if self.disposed.replace(true) {
            return;
        }
        target_remove_event_listener(self.target, &self.event_type, self.callback);
        self.callback.dispose_handle();
    }
}

impl Drop for DisposableListenerGuard {
    fn drop(&mut self) {
        self.dispose_now();
    }
}

/// Handle returned when attaching a DOM event listener via `.on(...)`, allowing explicit removal.
///
/// Listeners created with [`EventListener::attach_disposable`] also detach and deterministically
/// dispose their Rust closure captures when [`remove`](Self::remove) is called or when the last
/// cloned handle is dropped.
#[derive(Clone)]
pub struct EventListener {
    target: JsValue,
    event_type: String,
    callback: JsFn<(Event,), ()>,
    disposable: Option<Rc<DisposableListenerGuard>>,
}

impl EventListener {
    pub(crate) fn attach(target: JsValue, event_type: &str, callback: JsFn<(Event,), ()>) -> Self {
        target_add_event_listener(target, event_type, callback);
        Self {
            target,
            event_type: event_type.to_string(),
            callback,
            disposable: None,
        }
    }

    /// Attaches a DOM event listener backed by a disposable JavaScript callback whose captured
    /// Rust closure is deterministically released when [`remove`](Self::remove) is called or when
    /// the last cloned handle is dropped.
    #[must_use]
    pub fn attach_disposable(
        target: JsValue,
        event_type: &str,
        handler: impl FnMut(Event) + 'static,
    ) -> Self {
        let disposable = JsFn::<(Event,), ()>::new_disposable_mut(handler);
        let callback = disposable.as_fn();
        target_add_event_listener(target, event_type, callback);
        let _ = disposable.forget();
        let event_type = event_type.to_string();
        let guard = Rc::new(DisposableListenerGuard {
            target,
            event_type: event_type.clone(),
            callback,
            disposed: Cell::new(false),
        });
        Self {
            target,
            event_type,
            callback,
            disposable: Some(guard),
        }
    }

    /// Attaches a non-`'static` DOM event listener for the synchronous duration of `scope`,
    /// removing it automatically before returning or unwinding.
    pub fn on_scoped<Out>(
        target: JsValue,
        event_type: &str,
        handler: impl FnMut(Event),
        scope: impl FnOnce() -> Out,
    ) -> Out {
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
        self.callback
    }

    /// Removes this listener from its target (`target.removeEventListener(type, listener)`),
    /// disposing its closure captures if attached via [`attach_disposable`](Self::attach_disposable).
    pub fn remove(self) {
        if let Some(guard) = &self.disposable {
            guard.dispose_now();
        } else {
            target_remove_event_listener(self.target, &self.event_type, self.callback);
        }
    }
}

/// Attaches a non-`'static` DOM event listener for the synchronous duration of `scope`, removing it
/// automatically before returning or unwinding.
pub fn on_scoped<Out>(
    target: JsValue,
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
        ev_type(self).to_string()
    }

    /// Calls `event.preventDefault()`.
    pub fn prevent_default(self) {
        ev_prevent_default(self);
    }

    /// Calls `event.stopPropagation()`.
    pub fn stop_propagation(self) {
        ev_stop_propagation(self);
    }

    /// Calls `event.stopImmediatePropagation()`.
    pub fn stop_immediate_propagation(self) {
        ev_stop_immediate_propagation(self);
    }

    /// Returns `event.defaultPrevented`.
    #[must_use]
    pub fn default_prevented(self) -> bool {
        ev_default_prevented(self)
    }

    /// Returns `event.bubbles`.
    #[must_use]
    pub fn bubbles(self) -> bool {
        ev_bubbles(self)
    }

    /// Returns `event.cancelable`.
    #[must_use]
    pub fn cancelable(self) -> bool {
        ev_cancelable(self)
    }

    /// Returns `event.timeStamp` in milliseconds.
    #[must_use]
    pub fn time_stamp(self) -> f64 {
        ev_time_stamp(self)
    }

    /// Returns `event.target` as an [`Element`], if non-null.
    #[must_use]
    pub fn target(self) -> Option<Element> {
        ev_target(self)
    }

    /// Returns `event.currentTarget` as an [`Element`], if non-null.
    #[must_use]
    pub fn current_target(self) -> Option<Element> {
        ev_current_target(self)
    }

    /// Convenience accessor for `event.target.value`, returning an empty string if absent.
    #[must_use]
    pub fn target_value(self) -> String {
        ev_target_value(self).unwrap_or_default().to_string()
    }

    /// Convenience accessor for `event.target.checked`, returning `false` if absent.
    #[must_use]
    pub fn target_checked(self) -> bool {
        ev_target_checked(self).unwrap_or(false)
    }

    /// Reinterprets this event handle as a [`MouseEvent`].
    #[must_use]
    pub fn as_mouse(self) -> MouseEvent {
        MouseEvent(self.0)
    }

    /// Reinterprets this event handle as a [`PointerEvent`].
    #[must_use]
    pub fn as_pointer(self) -> PointerEvent {
        PointerEvent(self.0)
    }

    /// Reinterprets this event handle as a [`KeyboardEvent`].
    #[must_use]
    pub fn as_keyboard(self) -> KeyboardEvent {
        KeyboardEvent(self.0)
    }

    /// Reinterprets this event handle as an [`InputEvent`].
    #[must_use]
    pub fn as_input(self) -> InputEvent {
        InputEvent(self.0)
    }

    /// Reads `event.clientX` (mouse/pointer events).
    #[must_use]
    pub fn client_x(self) -> f64 {
        ev_client_x(self)
    }

    /// Reads `event.clientY` (mouse/pointer events).
    #[must_use]
    pub fn client_y(self) -> f64 {
        ev_client_y(self)
    }

    /// Reads `event.pageX` (mouse/pointer events).
    #[must_use]
    pub fn page_x(self) -> f64 {
        ev_page_x(self)
    }

    /// Reads `event.pageY` (mouse/pointer events).
    #[must_use]
    pub fn page_y(self) -> f64 {
        ev_page_y(self)
    }

    /// Reads `event.offsetX` (mouse/pointer events).
    #[must_use]
    pub fn offset_x(self) -> f64 {
        ev_offset_x(self)
    }

    /// Reads `event.offsetY` (mouse/pointer events).
    #[must_use]
    pub fn offset_y(self) -> f64 {
        ev_offset_y(self)
    }

    /// Reads `event.button` (0 = primary/left, 1 = middle, 2 = secondary/right).
    #[must_use]
    pub fn button(self) -> i32 {
        ev_button(self)
    }

    /// Reads `event.buttons` bitmask.
    #[must_use]
    pub fn buttons(self) -> i32 {
        ev_buttons(self)
    }

    /// Reads `event.key` (keyboard events), returning an empty string if absent.
    #[must_use]
    pub fn key(self) -> String {
        ev_key(self).unwrap_or_default().to_string()
    }

    /// Reads `event.code` (keyboard events), returning an empty string if absent.
    #[must_use]
    pub fn code(self) -> String {
        ev_code(self).unwrap_or_default().to_string()
    }

    /// Reads `event.repeat` (keyboard events).
    #[must_use]
    pub fn repeat(self) -> bool {
        ev_repeat(self)
    }

    /// Reads `event.altKey`.
    #[must_use]
    pub fn alt_key(self) -> bool {
        ev_alt_key(self)
    }

    /// Reads `event.ctrlKey`.
    #[must_use]
    pub fn ctrl_key(self) -> bool {
        ev_ctrl_key(self)
    }

    /// Reads `event.metaKey`.
    #[must_use]
    pub fn meta_key(self) -> bool {
        ev_meta_key(self)
    }

    /// Reads `event.shiftKey`.
    #[must_use]
    pub fn shift_key(self) -> bool {
        ev_shift_key(self)
    }
}

impl MouseEvent {
    /// Views this mouse event as a base [`Event`].
    #[must_use]
    pub fn as_event(self) -> Event {
        Event(self.0)
    }

    #[must_use]
    pub fn client_x(self) -> f64 {
        self.as_event().client_x()
    }

    #[must_use]
    pub fn client_y(self) -> f64 {
        self.as_event().client_y()
    }

    #[must_use]
    pub fn offset_x(self) -> f64 {
        self.as_event().offset_x()
    }

    #[must_use]
    pub fn offset_y(self) -> f64 {
        self.as_event().offset_y()
    }

    #[must_use]
    pub fn button(self) -> i32 {
        self.as_event().button()
    }

    #[must_use]
    pub fn buttons(self) -> i32 {
        self.as_event().buttons()
    }

    #[must_use]
    pub fn alt_key(self) -> bool {
        self.as_event().alt_key()
    }

    #[must_use]
    pub fn ctrl_key(self) -> bool {
        self.as_event().ctrl_key()
    }

    #[must_use]
    pub fn meta_key(self) -> bool {
        self.as_event().meta_key()
    }

    #[must_use]
    pub fn shift_key(self) -> bool {
        self.as_event().shift_key()
    }
}

impl PointerEvent {
    /// Views this pointer event as a base [`Event`].
    #[must_use]
    pub fn as_event(self) -> Event {
        Event(self.0)
    }

    /// Views this pointer event as a [`MouseEvent`].
    #[must_use]
    pub fn as_mouse(self) -> MouseEvent {
        MouseEvent(self.0)
    }

    /// Reads `event.pointerId`.
    #[must_use]
    pub fn pointer_id(self) -> i32 {
        pointer_id(self)
    }

    /// Reads `event.pointerType` (`"mouse"`, `"pen"`, `"touch"`).
    #[must_use]
    pub fn pointer_type(self) -> String {
        pointer_type(self).unwrap_or_default().to_string()
    }

    /// Reads `event.pressure` (`0.0..=1.0`).
    #[must_use]
    pub fn pressure(self) -> f64 {
        pointer_pressure(self)
    }

    /// Reads `event.isPrimary`.
    #[must_use]
    pub fn is_primary(self) -> bool {
        pointer_is_primary(self)
    }
}

impl KeyboardEvent {
    /// Views this keyboard event as a base [`Event`].
    #[must_use]
    pub fn as_event(self) -> Event {
        Event(self.0)
    }

    #[must_use]
    pub fn key(self) -> String {
        self.as_event().key()
    }

    #[must_use]
    pub fn code(self) -> String {
        self.as_event().code()
    }

    #[must_use]
    pub fn repeat(self) -> bool {
        self.as_event().repeat()
    }

    #[must_use]
    pub fn alt_key(self) -> bool {
        self.as_event().alt_key()
    }

    #[must_use]
    pub fn ctrl_key(self) -> bool {
        self.as_event().ctrl_key()
    }

    #[must_use]
    pub fn meta_key(self) -> bool {
        self.as_event().meta_key()
    }

    #[must_use]
    pub fn shift_key(self) -> bool {
        self.as_event().shift_key()
    }
}

impl InputEvent {
    /// Views this input event as a base [`Event`].
    #[must_use]
    pub fn as_event(self) -> Event {
        Event(self.0)
    }

    /// Reads `event.data`, if present.
    #[must_use]
    pub fn data(self) -> Option<String> {
        input_ev_data(self).map(str::to_string)
    }

    /// Reads `event.inputType`, if present.
    #[must_use]
    pub fn input_type(self) -> String {
        input_ev_type(self).unwrap_or_default().to_string()
    }

    /// Reads `event.isComposing`.
    #[must_use]
    pub fn is_composing(self) -> bool {
        input_ev_is_composing(self)
    }
}

js_bindings! {
    #[js(method = "addEventListener")]
    fn target_add_event_listener(target: JsValue, event_type: &str, listener: JsFn<(Event,), ()>);

    #[js(method = "removeEventListener")]
    fn target_remove_event_listener(target: JsValue, event_type: &str, listener: JsFn<(Event,), ()>);

    #[js(get = "type")]
    fn ev_type(ev: Event) -> &'static str;

    #[js(method = "preventDefault")]
    fn ev_prevent_default(ev: Event);

    #[js(method = "stopPropagation")]
    fn ev_stop_propagation(ev: Event);

    #[js(method = "stopImmediatePropagation")]
    fn ev_stop_immediate_propagation(ev: Event);

    #[js(get = "defaultPrevented")]
    fn ev_default_prevented(ev: Event) -> bool;

    #[js(get = "bubbles")]
    fn ev_bubbles(ev: Event) -> bool;

    #[js(get = "cancelable")]
    fn ev_cancelable(ev: Event) -> bool;

    #[js(get = "timeStamp")]
    fn ev_time_stamp(ev: Event) -> f64;

    #[js(get = "target", nullable)]
    fn ev_target(ev: Event) -> Option<Element>;

    #[js(get = "currentTarget", nullable)]
    fn ev_current_target(ev: Event) -> Option<Element>;

    #[js(get = "target.value", nullable)]
    fn ev_target_value(ev: Event) -> Option<&'static str>;

    #[js(get = "target.checked", nullable)]
    fn ev_target_checked(ev: Event) -> Option<bool>;

    #[js(get = "clientX")]
    fn ev_client_x(ev: Event) -> f64;

    #[js(get = "clientY")]
    fn ev_client_y(ev: Event) -> f64;

    #[js(get = "pageX")]
    fn ev_page_x(ev: Event) -> f64;

    #[js(get = "pageY")]
    fn ev_page_y(ev: Event) -> f64;

    #[js(get = "offsetX")]
    fn ev_offset_x(ev: Event) -> f64;

    #[js(get = "offsetY")]
    fn ev_offset_y(ev: Event) -> f64;

    #[js(get = "button")]
    fn ev_button(ev: Event) -> i32;

    #[js(get = "buttons")]
    fn ev_buttons(ev: Event) -> i32;

    #[js(get = "key", nullable)]
    fn ev_key(ev: Event) -> Option<&'static str>;

    #[js(get = "code", nullable)]
    fn ev_code(ev: Event) -> Option<&'static str>;

    #[js(get = "repeat")]
    fn ev_repeat(ev: Event) -> bool;

    #[js(get = "altKey")]
    fn ev_alt_key(ev: Event) -> bool;

    #[js(get = "ctrlKey")]
    fn ev_ctrl_key(ev: Event) -> bool;

    #[js(get = "metaKey")]
    fn ev_meta_key(ev: Event) -> bool;

    #[js(get = "shiftKey")]
    fn ev_shift_key(ev: Event) -> bool;

    #[js(get = "pointerId")]
    fn pointer_id(ev: PointerEvent) -> i32;

    #[js(get = "pointerType", nullable)]
    fn pointer_type(ev: PointerEvent) -> Option<&'static str>;

    #[js(get = "pressure")]
    fn pointer_pressure(ev: PointerEvent) -> f64;

    #[js(get = "isPrimary")]
    fn pointer_is_primary(ev: PointerEvent) -> bool;

    #[js(get = "data", nullable)]
    fn input_ev_data(ev: InputEvent) -> Option<&'static str>;

    #[js(get = "inputType", nullable)]
    fn input_ev_type(ev: InputEvent) -> Option<&'static str>;

    #[js(get = "isComposing")]
    fn input_ev_is_composing(ev: InputEvent) -> bool;
}

#[cfg(test)]
#[forbid(unsafe_code)]
mod tests {
    use super::{on_scoped, Event, EventListener};
    use mires::JsValue;

    #[test]
    fn event_listener_disposable_and_scoped_apis_compile_under_forbid_unsafe() {
        fn check_all(target: JsValue) {
            let mut count = 0_usize;
            let listener = EventListener::attach_disposable(target, "click", move |_ev: Event| {
                count += 1;
                let _ = count;
            });
            let cloned = listener.clone();
            let _cb = cloned.callback();
            listener.remove();
            drop(cloned);

            let mut local_hits = 0_usize;
            let result = on_scoped(
                target,
                "custom",
                |_ev: Event| {
                    local_hits += 1;
                },
                || 42_usize,
            );
            let _ = (local_hits, result);
        }
        let _keep: fn(JsValue) = check_all;
    }
}
