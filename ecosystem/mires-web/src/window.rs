//! Browser `Window` and `Location` bindings.

use alloc::string::{String, ToString};
use mires::{js_bindings, JsFn};

use crate::dom::{CssStyleDeclaration, Document, Element};
use crate::events::{dispatch_event, Event, EventListener, EventListenerOptions};
use crate::history::History;
use crate::navigator::{MediaQueryList, Navigator};
use crate::storage::{local_storage, session_storage, Storage};

js_bindings! {
    /// An opaque browser `Window` handle.
    #[js(ts = "Window")]
    pub type Window;

    /// An opaque browser `Location` handle (`window.location`).
    #[js(ts = "Location")]
    pub type Location;

    /// Returns the browser `window` global object.
    #[must_use]
    #[js(global, get = "window")]
    pub fn window() -> Window;

    #[js(rename_all = "camelCase")]
    impl Window {
        /// Returns `window.document`.
        #[must_use]
        #[js(getter)]
        pub fn document(self) -> Document;

        /// Returns `window.location`.
        #[must_use]
        #[js(getter)]
        pub fn location(self) -> Location;

        /// Returns `window.history`.
        #[must_use]
        #[js(getter)]
        pub fn history(self) -> History;

        /// Returns `window.navigator`.
        #[must_use]
        #[js(getter)]
        pub fn navigator(self) -> Navigator;

        /// Evaluates a CSS media query (`window.matchMedia(query)`).
        #[must_use]
        pub fn match_media(self, query: &str) -> MediaQueryList;

        #[js(method = "getComputedStyle")]
        fn raw_get_computed_style(self, element: Element) -> CssStyleDeclaration;

        #[js(method = "getComputedStyle")]
        fn raw_get_computed_style_pseudo(
            self,
            element: Element,
            pseudo: &str,
        ) -> CssStyleDeclaration;

        /// Returns `window.innerWidth` in CSS pixels.
        #[must_use]
        #[js(getter)]
        pub fn inner_width(self) -> f64;

        /// Returns `window.innerHeight` in CSS pixels.
        #[must_use]
        #[js(getter)]
        pub fn inner_height(self) -> f64;

        /// Returns `window.devicePixelRatio`.
        #[must_use]
        #[js(getter)]
        pub fn device_pixel_ratio(self) -> f64;

        /// Returns `window.scrollX` in CSS pixels.
        #[must_use]
        #[js(getter)]
        pub fn scroll_x(self) -> f64;

        /// Returns `window.scrollY` in CSS pixels.
        #[must_use]
        #[js(getter)]
        pub fn scroll_y(self) -> f64;

        /// Scrolls the viewport to `(x, y)` (`window.scrollTo(x, y)`).
        pub fn scroll_to(self, x: f64, y: f64);

        /// Displays an alert dialog (`window.alert(message)`).
        pub fn alert(self, message: &str);

        /// Displays a confirm dialog (`window.confirm(message)`).
        #[must_use]
        pub fn confirm(self, message: &str) -> bool;

        /// Opens a URL in the named target (`window.open(url, target)`).
        pub fn open(self, url: &str, target: &str);
    }

    impl Location {
        #[js(getter = "href")]
        fn raw_href(self) -> &'static str;

        /// Navigates to `url` (`location.href = url`).
        #[js(setter)]
        pub fn set_href(self, url: &str);

        #[js(getter = "origin")]
        fn raw_origin(self) -> &'static str;

        #[js(getter = "pathname")]
        fn raw_pathname(self) -> &'static str;

        #[js(getter = "search")]
        fn raw_search(self) -> &'static str;

        #[js(getter = "hash")]
        fn raw_hash(self) -> &'static str;

        /// Sets `location.hash`.
        #[js(setter)]
        pub fn set_hash(self, hash: &str);

        /// Reloads the current page (`location.reload()`).
        pub fn reload(self);

        /// Navigates to `url` (`location.assign(url)`).
        pub fn assign(self, url: &str);

        /// Replaces the current history entry and navigates (`location.replace(url)`).
        pub fn replace(self, url: &str);
    }
}

impl Window {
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

    /// Returns the resolved computed CSS styles for `element` (`window.getComputedStyle(element)`).
    #[must_use]
    pub fn get_computed_style(self, element: impl Into<Element>) -> CssStyleDeclaration {
        self.raw_get_computed_style(element.into())
    }

    /// Returns the resolved computed CSS styles for a pseudo-element of `element`
    /// (`window.getComputedStyle(element, pseudo)`, e.g. `"::before"`).
    #[must_use]
    pub fn get_computed_style_pseudo(
        self,
        element: impl Into<Element>,
        pseudo: &str,
    ) -> CssStyleDeclaration {
        self.raw_get_computed_style_pseudo(element.into(), pseudo)
    }

    /// Attaches a disposable event listener on `window` (`"resize"`, `"scroll"`, `"keydown"`,
    /// `"popstate"`, etc.) that removes itself and frees its closure captures on drop or `.remove()`.
    pub fn on(self, event_type: &str, handler: impl FnMut(Event) + 'static) -> EventListener {
        EventListener::attach_disposable(self, event_type, handler)
    }

    /// Attaches a disposable event listener with [`EventListenerOptions`] on `window`.
    pub fn on_with_options(
        self,
        event_type: &str,
        options: EventListenerOptions,
        handler: impl FnMut(Event) + 'static,
    ) -> EventListener {
        EventListener::attach_with_options(self, event_type, options, handler)
    }

    /// Attaches a typed [`JsFn`] event listener on `window`.
    pub fn on_fn(self, event_type: &str, listener: JsFn<(Event,), ()>) -> EventListener {
        EventListener::attach(self, event_type, listener)
    }

    /// Dispatches `event` synchronously on `window` (`window.dispatchEvent(event)`).
    pub fn dispatch_event(self, event: impl Into<Event>) -> bool {
        dispatch_event(self, event)
    }
}

impl Location {
    /// Returns the full URL (`location.href`).
    #[must_use]
    pub fn href(self) -> String {
        self.raw_href().to_string()
    }

    /// Returns `location.origin`.
    #[must_use]
    pub fn origin(self) -> String {
        self.raw_origin().to_string()
    }

    /// Returns `location.pathname`.
    #[must_use]
    pub fn pathname(self) -> String {
        self.raw_pathname().to_string()
    }

    /// Returns `location.search` (including leading `?` if non-empty).
    #[must_use]
    pub fn search(self) -> String {
        self.raw_search().to_string()
    }

    /// Returns `location.hash` (including leading `#` if non-empty).
    #[must_use]
    pub fn hash(self) -> String {
        self.raw_hash().to_string()
    }
}
