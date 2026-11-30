//! Browser `Window` and `Location` bindings.

use alloc::string::{String, ToString};
use mires::{js_bindings, js_opaque, HostHandle, JsFn};

use crate::dom::Document;
use crate::events::{Event, EventListener};
use crate::history::History;
use crate::storage::{local_storage, session_storage, Storage};

/// An opaque browser `Window` handle.
#[js_opaque(ts = "Window")]
#[derive(Clone, Copy)]
pub struct Window(pub HostHandle);

/// An opaque browser `Location` handle (`window.location`).
#[js_opaque(ts = "Location")]
#[derive(Clone, Copy)]
pub struct Location(pub HostHandle);

/// Returns the browser `window` global object.
#[must_use]
pub fn window() -> Window {
    js_window()
}

impl Window {
    /// Returns `window.document`.
    #[must_use]
    pub fn document(self) -> Document {
        win_document(self)
    }

    /// Returns `window.location`.
    #[must_use]
    pub fn location(self) -> Location {
        win_location(self)
    }

    /// Returns `window.history`.
    #[must_use]
    pub fn history(self) -> History {
        win_history(self)
    }

    /// Returns `window.localStorage`, if permitted.
    #[must_use]
    pub fn local_storage(self) -> Option<Storage> {
        let _ = self;
        local_storage()
    }

    /// Returns `window.sessionStorage`, if permitted.
    #[must_use]
    pub fn session_storage(self) -> Option<Storage> {
        let _ = self;
        session_storage()
    }

    /// Returns `window.innerWidth` in CSS pixels.
    #[must_use]
    pub fn inner_width(self) -> f64 {
        win_inner_width(self)
    }

    /// Returns `window.innerHeight` in CSS pixels.
    #[must_use]
    pub fn inner_height(self) -> f64 {
        win_inner_height(self)
    }

    /// Returns `window.devicePixelRatio`.
    #[must_use]
    pub fn device_pixel_ratio(self) -> f64 {
        win_device_pixel_ratio(self)
    }

    /// Returns `window.scrollX` in CSS pixels.
    #[must_use]
    pub fn scroll_x(self) -> f64 {
        win_scroll_x(self)
    }

    /// Returns `window.scrollY` in CSS pixels.
    #[must_use]
    pub fn scroll_y(self) -> f64 {
        win_scroll_y(self)
    }

    /// Scrolls the viewport to `(x, y)` (`window.scrollTo(x, y)`).
    pub fn scroll_to(self, x: f64, y: f64) {
        win_scroll_to(self, x, y);
    }

    /// Displays an alert dialog (`window.alert(message)`).
    pub fn alert(self, message: &str) {
        win_alert(self, message);
    }

    /// Displays a confirm dialog (`window.confirm(message)`).
    #[must_use]
    pub fn confirm(self, message: &str) -> bool {
        win_confirm(self, message)
    }

    /// Opens a URL in the named target (`window.open(url, target)`).
    pub fn open(self, url: &str, target: &str) {
        let _ = win_open(self, url, target);
    }

    /// Attaches an event listener on `window` (`"resize"`, `"scroll"`, `"keydown"`, `"popstate"`, etc.).
    pub fn on(self, event_type: &str, handler: impl FnMut(Event) + 'static) -> EventListener {
        self.on_fn(event_type, JsFn::new_mut(handler))
    }

    /// Attaches a typed [`JsFn`] event listener on `window`.
    pub fn on_fn(self, event_type: &str, listener: JsFn<(Event,), ()>) -> EventListener {
        EventListener::attach(self.as_value(), event_type, listener)
    }
}

impl Location {
    /// Returns the full URL (`location.href`).
    #[must_use]
    pub fn href(self) -> String {
        loc_href(self).to_string()
    }

    /// Navigates to `url` (`location.href = url`).
    pub fn set_href(self, url: &str) {
        loc_set_href(self, url);
    }

    /// Returns `location.origin`.
    #[must_use]
    pub fn origin(self) -> String {
        loc_origin(self).to_string()
    }

    /// Returns `location.pathname`.
    #[must_use]
    pub fn pathname(self) -> String {
        loc_pathname(self).to_string()
    }

    /// Returns `location.search` (including leading `?` if non-empty).
    #[must_use]
    pub fn search(self) -> String {
        loc_search(self).to_string()
    }

    /// Returns `location.hash` (including leading `#` if non-empty).
    #[must_use]
    pub fn hash(self) -> String {
        loc_hash(self).to_string()
    }

    /// Sets `location.hash`.
    pub fn set_hash(self, hash: &str) {
        loc_set_hash(self, hash);
    }

    /// Reloads the current page (`location.reload()`).
    pub fn reload(self) {
        loc_reload(self);
    }

    /// Navigates to `url` (`location.assign(url)`).
    pub fn assign(self, url: &str) {
        loc_assign(self, url);
    }

    /// Replaces the current history entry and navigates (`location.replace(url)`).
    pub fn replace(self, url: &str) {
        loc_replace(self, url);
    }
}

js_bindings! {
    #[js(global, get = "window")]
    fn js_window() -> Window;

    #[js(get = "document")]
    fn win_document(w: Window) -> Document;

    #[js(get = "location")]
    fn win_location(w: Window) -> Location;

    #[js(get = "history")]
    fn win_history(w: Window) -> History;

    #[js(get = "innerWidth")]
    fn win_inner_width(w: Window) -> f64;

    #[js(get = "innerHeight")]
    fn win_inner_height(w: Window) -> f64;

    #[js(get = "devicePixelRatio")]
    fn win_device_pixel_ratio(w: Window) -> f64;

    #[js(get = "scrollX")]
    fn win_scroll_x(w: Window) -> f64;

    #[js(get = "scrollY")]
    fn win_scroll_y(w: Window) -> f64;

    #[js(method = "scrollTo")]
    fn win_scroll_to(w: Window, x: f64, y: f64);

    #[js(method = "alert")]
    fn win_alert(w: Window, message: &str);

    #[js(method = "confirm")]
    fn win_confirm(w: Window, message: &str) -> bool;

    #[js(method = "open", nullable)]
    fn win_open(w: Window, url: &str, target: &str) -> Option<Window>;

    #[js(get = "href")]
    fn loc_href(l: Location) -> &'static str;

    #[js(set = "href")]
    fn loc_set_href(l: Location, url: &str);

    #[js(get = "origin")]
    fn loc_origin(l: Location) -> &'static str;

    #[js(get = "pathname")]
    fn loc_pathname(l: Location) -> &'static str;

    #[js(get = "search")]
    fn loc_search(l: Location) -> &'static str;

    #[js(get = "hash")]
    fn loc_hash(l: Location) -> &'static str;

    #[js(set = "hash")]
    fn loc_set_hash(l: Location, hash: &str);

    #[js(method = "reload")]
    fn loc_reload(l: Location);

    #[js(method = "assign")]
    fn loc_assign(l: Location, url: &str);

    #[js(method = "replace")]
    fn loc_replace(l: Location, url: &str);
}
