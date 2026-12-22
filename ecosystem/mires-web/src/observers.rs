//! RAII browser observer bindings (`ResizeObserver`, `IntersectionObserver`, `MutationObserver`).
//!
//! Dropping any observer handle automatically invokes `.disconnect()` and disposes its captured
//! Rust callback so observers cannot silently leak. Call `.forget()` to keep an observer active
//! until page unload.

use alloc::string::String;
use alloc::vec::Vec;
use mires::{js_bindings, DisposableCallback, JsArray, JsError, JsFn, JsObject, JsValue};

use crate::dom::{DomRect, Element, Node, NodeList};

js_bindings! {
    #[js(js_name = "ResizeObserver")]
    type RawResizeObserver;

    /// An opaque browser `ResizeObserverEntry` handle.
    #[js(ts = "ResizeObserverEntry")]
    pub type ResizeObserverEntry;

    #[js(js_name = "IntersectionObserver")]
    type RawIntersectionObserver;

    /// An opaque browser `IntersectionObserverEntry` handle.
    #[js(ts = "IntersectionObserverEntry")]
    pub type IntersectionObserverEntry;

    #[js(js_name = "MutationObserver")]
    type RawMutationObserver;

    /// An opaque browser `MutationRecord` handle.
    #[js(ts = "MutationRecord")]
    pub type MutationRecord;

    impl RawResizeObserver {
        #[js(constructor)]
        fn new(cb: JsFn<(JsArray<JsValue>,), ()>) -> Self;

        fn observe(self, target: Element);
        fn unobserve(self, target: Element);
        fn disconnect(self);
    }

    #[js(rename_all = "camelCase")]
    impl ResizeObserverEntry {
        /// Returns the observed [`Element`] (`entry.target`).
        #[must_use]
        #[js(getter)]
        pub fn target(self) -> Element;

        /// Returns the element's content-box [`DomRect`] (`entry.contentRect`).
        #[must_use]
        #[js(getter)]
        pub fn content_rect(self) -> DomRect;
    }

    #[js(rename_all = "camelCase")]
    impl RawIntersectionObserver {
        #[js(constructor)]
        fn new(cb: JsFn<(JsArray<JsValue>,), ()>) -> Self;

        #[js(constructor, fallible)]
        fn new_with_options(
            cb: JsFn<(JsArray<JsValue>,), ()>,
            options: JsValue,
        ) -> Result<Self, JsValue>;

        fn observe(self, target: Element);
        fn unobserve(self, target: Element);
        fn disconnect(self);
        fn take_records(self) -> JsArray<JsValue>;
    }

    #[js(rename_all = "camelCase")]
    impl IntersectionObserverEntry {
        /// Returns the observed [`Element`] (`entry.target`).
        #[must_use]
        #[js(getter)]
        pub fn target(self) -> Element;

        /// Returns `true` when the target intersects the root (`entry.isIntersecting`).
        #[must_use]
        #[js(getter)]
        pub fn is_intersecting(self) -> bool;

        /// Returns the visible fraction (`0.0..=1.0`, `entry.intersectionRatio`).
        #[must_use]
        #[js(getter)]
        pub fn intersection_ratio(self) -> f64;

        /// Returns the target's bounding box (`entry.boundingClientRect`).
        #[must_use]
        #[js(getter)]
        pub fn bounding_client_rect(self) -> DomRect;

        /// Returns the intersecting region (`entry.intersectionRect`).
        #[must_use]
        #[js(getter)]
        pub fn intersection_rect(self) -> DomRect;

        /// Returns the root bounds (`entry.rootBounds`), if available.
        #[must_use]
        #[js(getter, nullable)]
        pub fn root_bounds(self) -> Option<DomRect>;

        /// Returns the intersection timestamp in milliseconds (`entry.time`).
        #[must_use]
        #[js(getter)]
        pub fn time(self) -> f64;
    }

    #[js(rename_all = "camelCase")]
    impl RawMutationObserver {
        #[js(constructor)]
        fn new(cb: JsFn<(JsArray<JsValue>,), ()>) -> Self;

        #[js(method = "observe", fallible)]
        fn observe(self, target: Node, options: JsValue) -> Result<(), JsValue>;

        fn disconnect(self);
        fn take_records(self) -> JsArray<JsValue>;
    }

    #[js(rename_all = "camelCase")]
    impl MutationRecord {
        #[js(getter = "type")]
        fn raw_type(self) -> &'static str;

        /// Returns the mutated DOM [`Node`] (`record.target`).
        #[must_use]
        #[js(getter)]
        pub fn target(self) -> Node;

        /// Returns the nodes added in a `"childList"` mutation (`record.addedNodes`).
        #[must_use]
        #[js(getter)]
        pub fn added_nodes(self) -> NodeList;

        /// Returns the nodes removed in a `"childList"` mutation (`record.removedNodes`).
        #[must_use]
        #[js(getter)]
        pub fn removed_nodes(self) -> NodeList;

        /// Returns the previous sibling of added/removed nodes (`record.previousSibling`).
        #[must_use]
        #[js(getter, nullable)]
        pub fn previous_sibling(self) -> Option<Node>;

        /// Returns the next sibling of added/removed nodes (`record.nextSibling`).
        #[must_use]
        #[js(getter, nullable)]
        pub fn next_sibling(self) -> Option<Node>;

        #[js(getter = "attributeName", nullable)]
        fn raw_attribute_name(self) -> Option<&'static str>;

        #[js(getter = "oldValue", nullable)]
        fn raw_old_value(self) -> Option<&'static str>;
    }
}

type ObserverCallback = DisposableCallback<(JsArray<JsValue>,), ()>;

fn collect_entries<T>(raw: JsArray<JsValue>, wrap: fn(JsValue) -> T) -> Vec<T> {
    let len = raw.len();
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        out.push(wrap(raw.get(i)));
    }
    out
}

/// RAII wrapper around a browser `ResizeObserver`.
///
/// Automatically calls `observer.disconnect()` and disposes its Rust callback on drop unless
/// [`forget`](Self::forget) is called.
///
/// ```compile_fail
/// use mires_web::ResizeObserver;
///
/// fn cannot_double_forget(obs: ResizeObserver) {
///     obs.forget();
///     obs.forget();
/// }
/// ```
#[must_use = "dropping ResizeObserver immediately disconnects it; keep it alive or call `.forget()`"]
pub struct ResizeObserver {
    active: Option<(RawResizeObserver, ObserverCallback)>,
}

impl ResizeObserver {
    /// Creates a new `ResizeObserver` invoking `callback` with each batch of
    /// [`ResizeObserverEntry`] values.
    pub fn new(mut callback: impl FnMut(Vec<ResizeObserverEntry>) + 'static) -> Self {
        let disposable = JsFn::<(JsArray<JsValue>,), ()>::new_disposable_mut(
            move |entries: JsArray<JsValue>| {
                callback(collect_entries(
                    entries,
                    ResizeObserverEntry::from_value_unchecked,
                ));
            },
        );
        let raw = RawResizeObserver::new(disposable.as_fn());
        Self {
            active: Some((raw, disposable)),
        }
    }

    /// Starts observing size changes on `target` (`observer.observe(target)`).
    pub fn observe(&self, target: impl Into<Element>) {
        if let Some((raw, _)) = &self.active {
            raw.observe(target.into());
        }
    }

    /// Stops observing size changes on `target` (`observer.unobserve(target)`).
    pub fn unobserve(&self, target: impl Into<Element>) {
        if let Some((raw, _)) = &self.active {
            raw.unobserve(target.into());
        }
    }

    /// Stops observing all targets (`observer.disconnect()`).
    pub fn disconnect(&self) {
        if let Some((raw, _)) = &self.active {
            raw.disconnect();
        }
    }

    /// Detaches RAII cleanup so this observer remains active until page unload.
    pub fn forget(mut self) {
        if let Some((_, disposable)) = self.active.take() {
            let _ = disposable.forget();
        }
    }
}

impl Drop for ResizeObserver {
    fn drop(&mut self) {
        if let Some((raw, disposable)) = self.active.take() {
            raw.disconnect();
            drop(disposable);
        }
    }
}

/// Configuration builder for [`IntersectionObserver::with_options`].
#[derive(Clone, Default)]
pub struct IntersectionObserverInit {
    root: Option<Node>,
    root_margin: Option<String>,
    thresholds: Vec<f64>,
}

impl IntersectionObserverInit {
    /// Creates default `IntersectionObserver` options (viewport root, `"0px"` margin, threshold `0`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the scroll container root (`options.root`; accepts an [`Element`] or `Document`).
    #[must_use]
    pub fn root(mut self, root: impl Into<Node>) -> Self {
        self.root = Some(root.into());
        self
    }

    /// Sets the CSS margin around the root (`options.rootMargin`, e.g. `"0px 0px 100px 0px"`).
    #[must_use]
    pub fn root_margin(mut self, margin: impl Into<String>) -> Self {
        self.root_margin = Some(margin.into());
        self
    }

    /// Appends a visibility ratio threshold in `0.0..=1.0` (`options.threshold`).
    #[must_use]
    pub fn threshold(mut self, ratio: f64) -> Self {
        self.thresholds.push(ratio);
        self
    }

    /// Replaces the visibility ratio thresholds (`options.threshold`).
    #[must_use]
    pub fn thresholds(mut self, ratios: impl Into<Vec<f64>>) -> Self {
        self.thresholds = ratios.into();
        self
    }

    /// Returns the configured `rootMargin`, if set.
    #[must_use]
    pub fn root_margin_str(&self) -> Option<&str> {
        self.root_margin.as_deref()
    }

    /// Returns the configured visibility thresholds.
    #[must_use]
    pub fn threshold_values(&self) -> &[f64] {
        &self.thresholds
    }

    fn into_js_object(self) -> JsValue {
        let obj = JsObject::new();
        if let Some(root) = self.root {
            let _ = obj.set("root", root);
        }
        if let Some(margin) = self.root_margin {
            let _ = obj.set("rootMargin", JsValue::erase(margin.as_str()));
        }
        match self.thresholds.as_slice() {
            [] => {}
            [single] => {
                let _ = obj.set("threshold", *single);
            }
            many => {
                let mut arr = JsArray::<f64>::new();
                for t in many {
                    arr.push(*t);
                }
                let _ = obj.set("threshold", arr);
            }
        }
        obj.as_value()
    }
}

/// RAII wrapper around a browser `IntersectionObserver`.
///
/// Automatically calls `observer.disconnect()` and disposes its Rust callback on drop unless
/// [`forget`](Self::forget) is called.
///
/// ```compile_fail
/// use mires_web::IntersectionObserver;
///
/// fn cannot_double_forget(obs: IntersectionObserver) {
///     obs.forget();
///     obs.forget();
/// }
/// ```
#[must_use = "dropping IntersectionObserver immediately disconnects it; keep it alive or call `.forget()`"]
pub struct IntersectionObserver {
    active: Option<(RawIntersectionObserver, ObserverCallback)>,
}

impl IntersectionObserver {
    /// Creates an `IntersectionObserver` with default viewport options.
    pub fn new(mut callback: impl FnMut(Vec<IntersectionObserverEntry>) + 'static) -> Self {
        let disposable = JsFn::<(JsArray<JsValue>,), ()>::new_disposable_mut(
            move |entries: JsArray<JsValue>| {
                callback(collect_entries(
                    entries,
                    IntersectionObserverEntry::from_value_unchecked,
                ));
            },
        );
        let raw = RawIntersectionObserver::new(disposable.as_fn());
        Self {
            active: Some((raw, disposable)),
        }
    }

    /// Creates an `IntersectionObserver` with explicit [`IntersectionObserverInit`] options.
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if `rootMargin` is malformed or any threshold is outside `0.0..=1.0`.
    pub fn with_options(
        options: IntersectionObserverInit,
        mut callback: impl FnMut(Vec<IntersectionObserverEntry>) + 'static,
    ) -> Result<Self, JsError> {
        let disposable = JsFn::<(JsArray<JsValue>,), ()>::new_disposable_mut(
            move |entries: JsArray<JsValue>| {
                callback(collect_entries(
                    entries,
                    IntersectionObserverEntry::from_value_unchecked,
                ));
            },
        );
        let raw =
            RawIntersectionObserver::new_with_options(disposable.as_fn(), options.into_js_object())
                .map_err(|err| crate::js_err("invalid IntersectionObserver options", err))?;
        Ok(Self {
            active: Some((raw, disposable)),
        })
    }

    /// Starts observing `target` (`observer.observe(target)`).
    pub fn observe(&self, target: impl Into<Element>) {
        if let Some((raw, _)) = &self.active {
            raw.observe(target.into());
        }
    }

    /// Stops observing `target` (`observer.unobserve(target)`).
    pub fn unobserve(&self, target: impl Into<Element>) {
        if let Some((raw, _)) = &self.active {
            raw.unobserve(target.into());
        }
    }

    /// Stops observing all targets (`observer.disconnect()`).
    pub fn disconnect(&self) {
        if let Some((raw, _)) = &self.active {
            raw.disconnect();
        }
    }

    /// Drains pending intersection entries synchronously (`observer.takeRecords()`).
    #[must_use]
    pub fn take_records(&self) -> Vec<IntersectionObserverEntry> {
        let Some((raw, _)) = &self.active else {
            return Vec::new();
        };
        collect_entries(
            raw.take_records(),
            IntersectionObserverEntry::from_value_unchecked,
        )
    }

    /// Detaches RAII cleanup so this observer remains active until page unload.
    pub fn forget(mut self) {
        if let Some((_, disposable)) = self.active.take() {
            let _ = disposable.forget();
        }
    }
}

impl Drop for IntersectionObserver {
    fn drop(&mut self) {
        if let Some((raw, disposable)) = self.active.take() {
            raw.disconnect();
            drop(disposable);
        }
    }
}

impl MutationRecord {
    /// Returns the mutation kind (`"attributes"`, `"characterData"`, or `"childList"`).
    #[must_use]
    pub fn record_type(self) -> String {
        alloc::string::ToString::to_string(self.raw_type())
    }

    /// Returns the mutated attribute name (`record.attributeName`), if applicable.
    #[must_use]
    pub fn attribute_name(self) -> Option<String> {
        self.raw_attribute_name()
            .map(alloc::string::ToString::to_string)
    }

    /// Returns the previous attribute or text value (`record.oldValue`), if recorded.
    #[must_use]
    pub fn old_value(self) -> Option<String> {
        self.raw_old_value().map(alloc::string::ToString::to_string)
    }
}

/// Configuration builder for [`MutationObserver::observe`].
#[expect(
    clippy::struct_excessive_bools,
    reason = "mirrors the standard DOM MutationObserverInit dictionary's orthogonal boolean flags"
)]
#[derive(Clone, Default)]
pub struct MutationObserverInit {
    child_list: bool,
    attributes: bool,
    character_data: bool,
    subtree: bool,
    attribute_old_value: bool,
    character_data_old_value: bool,
    attribute_filter: Option<Vec<String>>,
}

impl MutationObserverInit {
    /// Creates an empty `MutationObserverInit` (at least one of `child_list`, `attributes`, or
    /// `character_data` must be enabled before passing to [`MutationObserver::observe`]).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Observes child additions and removals (`childList`).
    #[must_use]
    pub const fn child_list(mut self, enabled: bool) -> Self {
        self.child_list = enabled;
        self
    }

    /// Observes attribute changes (`attributes`).
    #[must_use]
    pub const fn attributes(mut self, enabled: bool) -> Self {
        self.attributes = enabled;
        self
    }

    /// Observes text/character-data changes (`characterData`).
    #[must_use]
    pub const fn character_data(mut self, enabled: bool) -> Self {
        self.character_data = enabled;
        self
    }

    /// Extends observation to all descendants (`subtree`).
    #[must_use]
    pub const fn subtree(mut self, enabled: bool) -> Self {
        self.subtree = enabled;
        self
    }

    /// Records previous attribute values in [`MutationRecord::old_value`] (`attributeOldValue`).
    #[must_use]
    pub const fn attribute_old_value(mut self, enabled: bool) -> Self {
        self.attribute_old_value = enabled;
        self
    }

    /// Records previous character data in [`MutationRecord::old_value`] (`characterDataOldValue`).
    #[must_use]
    pub const fn character_data_old_value(mut self, enabled: bool) -> Self {
        self.character_data_old_value = enabled;
        self
    }

    /// Restricts attribute observation to the listed attribute names (`attributeFilter`).
    #[must_use]
    pub fn attribute_filter(mut self, names: impl Into<Vec<String>>) -> Self {
        self.attribute_filter = Some(names.into());
        self
    }

    /// Returns whether `childList` observation is enabled.
    #[must_use]
    pub const fn is_child_list(&self) -> bool {
        self.child_list
    }

    /// Returns whether `attributes` observation is enabled.
    #[must_use]
    pub const fn is_attributes(&self) -> bool {
        self.attributes
    }

    /// Returns whether `characterData` observation is enabled.
    #[must_use]
    pub const fn is_character_data(&self) -> bool {
        self.character_data
    }

    /// Returns whether `subtree` observation is enabled.
    #[must_use]
    pub const fn is_subtree(&self) -> bool {
        self.subtree
    }

    fn to_js_object(&self) -> JsValue {
        let obj = JsObject::new();
        if self.child_list {
            let _ = obj.set("childList", true);
        }
        if self.attributes {
            let _ = obj.set("attributes", true);
        }
        if self.character_data {
            let _ = obj.set("characterData", true);
        }
        if self.subtree {
            let _ = obj.set("subtree", true);
        }
        if self.attribute_old_value {
            let _ = obj.set("attributeOldValue", true);
        }
        if self.character_data_old_value {
            let _ = obj.set("characterDataOldValue", true);
        }
        if let Some(filter) = &self.attribute_filter {
            let mut arr = JsArray::<JsValue>::new();
            for name in filter {
                arr.push(JsValue::erase(name.as_str()));
            }
            let _ = obj.set("attributeFilter", arr);
        }
        obj.as_value()
    }
}

/// RAII wrapper around a browser `MutationObserver`.
///
/// Automatically calls `observer.disconnect()` and disposes its Rust callback on drop unless
/// [`forget`](Self::forget) is called.
///
/// ```compile_fail
/// use mires_web::MutationObserver;
///
/// fn cannot_double_forget(obs: MutationObserver) {
///     obs.forget();
///     obs.forget();
/// }
/// ```
#[must_use = "dropping MutationObserver immediately disconnects it; keep it alive or call `.forget()`"]
pub struct MutationObserver {
    active: Option<(RawMutationObserver, ObserverCallback)>,
}

impl MutationObserver {
    /// Creates a new `MutationObserver` invoking `callback` with each batch of [`MutationRecord`]
    /// values.
    pub fn new(mut callback: impl FnMut(Vec<MutationRecord>) + 'static) -> Self {
        let disposable = JsFn::<(JsArray<JsValue>,), ()>::new_disposable_mut(
            move |records: JsArray<JsValue>| {
                callback(collect_entries(
                    records,
                    MutationRecord::from_value_unchecked,
                ));
            },
        );
        let raw = RawMutationObserver::new(disposable.as_fn());
        Self {
            active: Some((raw, disposable)),
        }
    }

    /// Starts observing DOM mutations on `target` according to `options` (`observer.observe`).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if `options` is invalid (for example none of `child_list`, `attributes`,
    /// or `character_data` is set).
    pub fn observe(
        &self,
        target: impl Into<Node>,
        options: &MutationObserverInit,
    ) -> Result<(), JsError> {
        let Some((raw, _)) = &self.active else {
            return Err(JsError::new("MutationObserver is no longer active"));
        };
        raw.observe(target.into(), options.to_js_object())
            .map_err(|err| crate::js_err("MutationObserver.observe failed", err))
    }

    /// Stops observing all targets (`observer.disconnect()`).
    pub fn disconnect(&self) {
        if let Some((raw, _)) = &self.active {
            raw.disconnect();
        }
    }

    /// Drains pending mutation records synchronously (`observer.takeRecords()`).
    #[must_use]
    pub fn take_records(&self) -> Vec<MutationRecord> {
        let Some((raw, _)) = &self.active else {
            return Vec::new();
        };
        collect_entries(raw.take_records(), MutationRecord::from_value_unchecked)
    }

    /// Detaches RAII cleanup so this observer remains active until page unload.
    pub fn forget(mut self) {
        if let Some((_, disposable)) = self.active.take() {
            let _ = disposable.forget();
        }
    }
}

impl Drop for MutationObserver {
    fn drop(&mut self) {
        if let Some((raw, disposable)) = self.active.take() {
            raw.disconnect();
            drop(disposable);
        }
    }
}
