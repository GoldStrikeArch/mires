//! The Virtualizer of @tanstack/virtual-core for one vertical lane anchored at the start.
//!
//! The instance is shared by the page, React's state and the listeners, and `on_change` can come
//! back to it from inside `flushSync`. So its fields are cells, and no borrow lasts while a
//! callback of the options runs, except for `estimate_size`, which has no access to the instance.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use mires::{JsFn, JsObject, JsValue};
use mires_web::dom::Element;

use crate::measurements::{
    IndexDeps, ItemDeps, MeasurementDeps, MeasurementOptions, Measurements, NotifyDeps, RangeDeps,
    Resize, Sizes,
};
use crate::memo::{ById, Memo};
use crate::options::{Config, Extent, Options, Range, Rect, VirtualItem};
use crate::page::{self, ResizeObserver, Window};

#[derive(Clone, Copy, PartialEq)]
pub enum Direction {
    Idle,
    Forward,
    Backward,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Align {
    Start,
    Center,
    End,
    Auto,
}

impl Align {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Start => "start",
            Self::Center => "center",
            Self::End => "end",
            Self::Auto => "auto",
        }
    }
}

enum ScrollEventKind {
    Spurious,
    /// The offset the instance wrote itself.
    ReadBack(f64),
    External,
}

type ShouldAdjust = Rc<dyn Fn(&VirtualItem, f64, &Virtualizer) -> bool>;

pub struct Virtualizer {
    options: RefCell<Rc<Options>>,
    own_initial_offset: Cell<bool>,
    detached_from: Cell<Option<Element>>,
    last_seen_offset: Cell<Option<f64>>,
    scroll_element: Cell<Option<Element>>,
    target_window: Cell<Option<Window>>,
    unsubs: RefCell<Vec<Box<dyn FnOnce()>>>,
    is_scrolling: Cell<bool>,
    scroll_direction: Cell<Direction>,
    scroll_rect: Cell<Option<Rect>>,
    scroll_offset: Cell<Option<f64>>,
    measurements_cache: RefCell<Rc<Measurements>>,
    item_size_cache: RefCell<Sizes>,
    item_size_cache_version: Cell<usize>,
    built_measurement_options: RefCell<Option<Rc<MeasurementOptions>>>,
    /// None before the first build.
    built_item_size_cache_version: Cell<Option<usize>>,
    pending_resizes: RefCell<Vec<Resize>>,
    pending_min: Cell<Option<usize>>,
    hold_offset: Cell<f64>,
    reported_overscroll: Cell<bool>,
    trailing: Cell<f64>,
    drawn_list_end: Cell<f64>,
    /// The target of the last scroll the instance made.
    pending_write: Cell<Option<f64>>,
    is_touching: Cell<bool>,
    range: Cell<Option<Range>>,
    should_adjust_scroll_position_on_item_size_change: RefCell<Option<ShouldAdjust>>,

    notify_memo: Memo<NotifyDeps, ()>,
    measurement_options_memo: Memo<MeasurementOptions, Option<Rc<MeasurementOptions>>>,
    measurements_memo: Memo<MeasurementDeps, Rc<Measurements>>,
    range_memo: Memo<RangeDeps, Option<Range>>,
    indexes_memo: Memo<IndexDeps, Rc<Vec<usize>>>,
    items_memo: Memo<ItemDeps, Rc<Vec<Rc<VirtualItem>>>>,
}

impl Virtualizer {
    pub fn new(config: &Config) -> Self {
        let measurements = Rc::new(Measurements::default());
        Self {
            options: RefCell::new(Rc::new(Options::new(config))),
            own_initial_offset: Cell::new(config.initial_offset.is_some()),
            detached_from: Cell::new(None),
            last_seen_offset: Cell::new(None),
            scroll_element: Cell::new(None),
            target_window: Cell::new(None),
            unsubs: RefCell::new(Vec::new()),
            is_scrolling: Cell::new(false),
            scroll_direction: Cell::new(Direction::Idle),
            scroll_rect: Cell::new(None),
            scroll_offset: Cell::new(None),
            measurements_cache: RefCell::new(Rc::clone(&measurements)),
            item_size_cache: RefCell::new(Sizes::new()),
            item_size_cache_version: Cell::new(0),
            built_measurement_options: RefCell::new(None),
            built_item_size_cache_version: Cell::new(None),
            pending_resizes: RefCell::new(Vec::new()),
            pending_min: Cell::new(None),
            hold_offset: Cell::new(0.0),
            reported_overscroll: Cell::new(false),
            trailing: Cell::new(0.0),
            drawn_list_end: Cell::new(f64::INFINITY),
            pending_write: Cell::new(None),
            is_touching: Cell::new(false),
            range: Cell::new(None),
            should_adjust_scroll_position_on_item_size_change: RefCell::new(None),
            notify_memo: Memo::new(
                Some(NotifyDeps {
                    is_scrolling: false,
                    range: None,
                }),
                (),
            ),
            measurement_options_memo: Memo::new(None, None),
            measurements_memo: Memo::new(None, measurements),
            range_memo: Memo::new(None, None),
            indexes_memo: Memo::new(None, Rc::new(Vec::new())),
            items_memo: Memo::new(None, Rc::new(Vec::new())),
        }
    }

    pub fn set_options(&self, config: &Config) {
        self.own_initial_offset.set(config.initial_offset.is_some());
        self.options.replace(Rc::new(Options::new(config)));
    }

    pub fn set_should_adjust_scroll_position_on_item_size_change(&self, predicate: ShouldAdjust) {
        self.should_adjust_scroll_position_on_item_size_change
            .replace(Some(predicate));
    }

    pub fn scroll_offset(&self) -> Option<f64> {
        self.scroll_offset.get()
    }

    fn options(&self) -> Rc<Options> {
        Rc::clone(&self.options.borrow())
    }

    fn notify(&self, sync: bool) {
        if let Some(on_change) = &self.options().on_change {
            on_change(self, sync);
        }
    }

    fn maybe_notify(&self) {
        self.calculate_range();
        let is_scrolling = self.is_scrolling.get();
        if self.notify_memo.changed(NotifyDeps {
            is_scrolling,
            range: self.range.get(),
        }) {
            self.notify(is_scrolling);
        }
    }

    fn get_size(&self) -> f64 {
        let options = self.options.borrow();
        if !options.enabled {
            self.scroll_rect.set(None);
            return 0.0;
        }
        let rect = self.scroll_rect.get().unwrap_or(options.initial_rect);
        self.scroll_rect.set(Some(rect));
        rect.height
    }

    fn get_scroll_offset(&self) -> f64 {
        let options = self.options.borrow();
        if !options.enabled {
            self.scroll_offset.set(None);
            return 0.0;
        }
        let offset = self.scroll_offset.get().unwrap_or(options.initial_offset);
        self.scroll_offset.set(Some(offset));
        offset
    }

    fn get_measurement_options(&self) -> Rc<MeasurementOptions> {
        let deps = {
            let options = self.options.borrow();
            MeasurementOptions {
                count: options.count,
                padding_start: options.padding_start,
                scroll_margin: options.scroll_margin,
                get_item_key: options.get_item_key,
                enabled: options.enabled,
                lanes: options.lanes,
                lane_assignment_mode: options.lane_assignment_mode,
                gap: options.gap,
            }
        };
        let memo = &self.measurement_options_memo;
        if memo.changed(deps) {
            self.pending_min.set(None);
            memo.set_result(memo.deps().map(Rc::new));
        }
        memo.result().expect("the first call computed it")
    }

    fn only_pending_resizes_since_build(&self) -> bool {
        self.built_item_size_cache_version
            .get()
            .is_some_and(|version| {
                self.item_size_cache_version.get() == version + self.pending_resizes.borrow().len()
            })
    }

    fn is_built_with_current_options(&self) -> bool {
        let measured = self.get_measurement_options();
        self.built_measurement_options
            .borrow()
            .as_ref()
            .is_some_and(|built| Rc::ptr_eq(built, &measured))
    }

    fn can_shift_from_pending_resizes(&self) -> bool {
        self.options.borrow().lanes == 1
            && self.is_built_with_current_options()
            && self.only_pending_resizes_since_build()
    }

    fn keeps_keys(&self, measured: &MeasurementOptions) -> bool {
        let measurements = self.measurements_cache.borrow();
        let resizes = self.pending_resizes.borrow();
        resizes.iter().all(|resize| {
            measurements.key_at(resize.index) == (measured.get_item_key)(resize.index)
        })
    }

    fn get_measurements(&self) -> Rc<Measurements> {
        let measured = self.get_measurement_options();
        let version = self.item_size_cache_version.get();
        if !self.measurements_memo.changed(MeasurementDeps {
            options: ById(Rc::clone(&measured)),
            version,
        }) {
            return self.measurements_memo.result();
        }
        let shift = !self.pending_resizes.borrow().is_empty()
            && self.can_shift_from_pending_resizes()
            && self.keeps_keys(&measured);
        self.built_measurement_options
            .replace(Some(Rc::clone(&measured)));
        self.built_item_size_cache_version.set(Some(version));
        let resizes = self.pending_resizes.take();
        let next = if measured.enabled {
            let min = self.pending_min.take().unwrap_or(0);
            let previous = Rc::clone(&self.measurements_cache.borrow());
            let options = self.options();
            let sizes = self.item_size_cache.borrow();
            if shift {
                previous.shifted(&resizes, &sizes, &options)
            } else {
                previous.rebuilt(&measured, min, &sizes, &options)
            }
        } else {
            self.item_size_cache.borrow_mut().clear();
            Measurements::default()
        };
        let next = Rc::new(next);
        self.measurements_cache.replace(Rc::clone(&next));
        self.measurements_memo.set_result(Rc::clone(&next));
        next
    }

    fn calculate_range(&self) -> Option<Range> {
        let measurements = self.get_measurements();
        let outer_size = self.get_size();
        let scroll_offset = self.get_scroll_offset();
        let lanes = self.options.borrow().lanes;
        let list_end = self.get_layout_total_size() + self.options.borrow().scroll_margin;
        let trailing = self.trailing.get();
        let deps = RangeDeps {
            measurements: ById(Rc::clone(&measurements)),
            outer_size,
            scroll_offset,
            lanes,
            list_end,
            trailing,
        };
        if self.range_memo.changed(deps) {
            let range = if measurements.len == 0 || outer_size == 0.0 {
                None
            } else {
                let max_scroll_offset = (list_end + trailing - outer_size).max(0.0);
                Some(measurements.find_range(
                    outer_size,
                    scroll_offset.min(max_scroll_offset),
                    lanes,
                ))
            };
            self.range.set(range);
            self.range_memo.set_result(range);
        }
        self.range_memo.result()
    }

    fn get_virtual_indexes(&self) -> Rc<Vec<usize>> {
        let range = self.calculate_range();
        self.notify_memo.set_deps(NotifyDeps {
            is_scrolling: self.is_scrolling.get(),
            range,
        });
        let options = self.options();
        let Options {
            range_extractor,
            overscan,
            count,
            lanes,
            ..
        } = *options;
        if self.indexes_memo.changed(IndexDeps {
            range_extractor,
            overscan,
            count,
            range,
            lanes,
        }) {
            let indexes = range.map_or_else(Vec::new, |range| {
                range_extractor(&Extent {
                    range,
                    overscan,
                    count,
                    lanes,
                })
            });
            self.indexes_memo.set_result(Rc::new(indexes));
        }
        self.indexes_memo.result()
    }

    pub fn get_virtual_items(&self) -> Rc<Vec<Rc<VirtualItem>>> {
        let indexes = self.get_virtual_indexes();
        let measurements = self.get_measurements();
        let hold = self.hold_offset.get();
        let deps = ItemDeps {
            indexes: ById(Rc::clone(&indexes)),
            measurements: ById(Rc::clone(&measurements)),
            hold,
        };
        if self.items_memo.changed(deps) {
            let items = indexes.iter().map(|&index| {
                let item = measurements.item_at(index);
                if hold == 0.0 {
                    return item;
                }
                let VirtualItem {
                    index,
                    key,
                    start,
                    size,
                    end,
                    lane,
                } = *item;
                Rc::new(VirtualItem {
                    index,
                    key,
                    start: start - hold,
                    size,
                    end: end - hold,
                    lane,
                })
            });
            self.items_memo.set_result(Rc::new(items.collect()));
        }
        self.items_memo.result()
    }

    fn get_layout_total_size(&self) -> f64 {
        let measurements = self.get_measurements();
        let options = self.options.borrow();
        let end = measurements
            .end()
            .unwrap_or(options.scroll_margin + options.padding_start);
        (end - options.scroll_margin + options.padding_end).max(0.0)
    }

    pub fn get_total_size(&self) -> f64 {
        let total = (self.get_layout_total_size() - self.hold_offset.get()).max(0.0);
        self.drawn_list_end
            .set(total + self.options.borrow().scroll_margin);
        total
    }

    fn element_max_scroll_offset(&self) -> Option<f64> {
        let element = self.scroll_element.get()?;
        Some(element.scroll_height() - element.client_height())
    }

    fn get_max_scroll_offset(&self) -> f64 {
        self.element_max_scroll_offset().unwrap_or(0.0) + self.hold_offset.get()
    }

    /// Space the element scrolls past the drawn list, such as its padding.
    fn read_trailing(&self, element_max: Option<f64>) {
        if let Some(element_max) = element_max {
            self.trailing
                .set((element_max + self.get_size() - self.drawn_list_end.get()).max(0.0));
        }
    }

    fn scroll_to_offset(&self, offset: f64) {
        self.pending_write.set(Some(offset));
        let Some(element) = self.scroll_element.get() else {
            return;
        };
        let options = JsObject::new();
        options.set("top", offset - self.hold_offset.get());
        options.set("behavior", JsValue::undefined());
        page::scroll_to(element, options.as_value());
        self.last_seen_offset.set(Some(element.scroll_top()));
    }

    fn is_unscrollable(&self) -> bool {
        let scroll_margin = self.options.borrow().scroll_margin;
        if self.get_layout_total_size() + scroll_margin - self.get_size() > 0.0 {
            return false;
        }
        let list_end =
            (self.get_layout_total_size() - self.hold_offset.get()).max(0.0) + scroll_margin;
        self.drawn_list_end.get() == list_end
            && self
                .element_max_scroll_offset()
                .is_some_and(|max| max <= 0.5)
    }

    /// A list that no longer fills its element is back at the top, without a scroll event.
    fn reset_unscrollable_offset(&self) {
        if self.scroll_element.get().is_none()
            || !self.options.borrow().enabled
            || self.reported_overscroll.get()
        {
            return;
        }
        let Some(target) = self.scroll_offset.get() else {
            return;
        };
        if target <= 0.0 || self.hold_offset.get() != 0.0 || !self.is_unscrollable() {
            return;
        }
        self.scroll_offset.set(Some(0.0));
        if self
            .pending_write
            .get()
            .is_some_and(|write| (write - target).abs() < 1.01)
        {
            self.pending_write.set(Some(0.0));
        }
        self.notify(false);
    }

    fn classify_scroll_event(&self, offset: f64, is_scrolling: bool) -> ScrollEventKind {
        match self.pending_write.get() {
            None if is_scrolling && self.scroll_offset.get() == Some(offset) => {
                ScrollEventKind::Spurious
            }
            Some(target) if (offset - target).abs() < 1.5 => ScrollEventKind::ReadBack(target),
            _ => ScrollEventKind::External,
        }
    }

    fn on_element_offset(&self, element_offset: f64, is_scrolling: bool) {
        let element_max = if is_scrolling {
            self.element_max_scroll_offset()
        } else {
            None
        };
        self.read_trailing(element_max);
        self.reported_overscroll
            .set(element_offset < 0.0 || element_max.is_some_and(|max| element_offset > max + 1.0));
        self.last_seen_offset.set(Some(element_offset));
        let mut offset = element_offset + self.hold_offset.get();
        match self.classify_scroll_event(offset, is_scrolling) {
            ScrollEventKind::Spurious => return,
            ScrollEventKind::ReadBack(target) => offset = target,
            ScrollEventKind::External => {}
        }
        self.pending_write.set(None);
        let prev_offset = self.get_scroll_offset();
        if !is_scrolling {
            self.scroll_direction.set(Direction::Idle);
        } else if prev_offset < offset {
            self.scroll_direction.set(Direction::Forward);
        } else if prev_offset > offset {
            self.scroll_direction.set(Direction::Backward);
        }
        self.scroll_offset.set(Some(offset));
        self.is_scrolling.set(is_scrolling);
        self.maybe_notify();
    }

    fn observe_touch(self: &Rc<Self>, element: Element) -> Box<dyn FnOnce()> {
        let options = JsObject::new();
        options.set("capture", true);
        options.set("passive", true);
        let options = options.as_value();
        let touch = |touching: bool| {
            let this = Rc::clone(self);
            JsFn::new(move || this.is_touching.set(touching))
        };
        let (on_touch_start, on_touch_end) = (touch(true), touch(false));
        page::add_event_listener(element, "touchstart", on_touch_start, options);
        page::add_event_listener(element, "touchend", on_touch_end, options);
        page::add_event_listener(element, "touchcancel", on_touch_end, options);
        let this = Rc::clone(self);
        Box::new(move || {
            page::remove_event_listener_with(element, "touchstart", on_touch_start, options);
            page::remove_event_listener_with(element, "touchend", on_touch_end, options);
            page::remove_event_listener_with(element, "touchcancel", on_touch_end, options);
            this.is_touching.set(false);
        })
    }

    /// Detaches the instance. The listeners it drops hold the only references it has to itself.
    pub fn cleanup(&self) {
        for unsubscribe in self.unsubs.take() {
            unsubscribe();
        }
        self.is_scrolling.set(false);
        self.scroll_direction.set(Direction::Idle);
        self.hold_offset.set(0.0);
        self.reported_overscroll.set(false);
        self.trailing.set(0.0);
        self.pending_write.set(None);
        if let Some(element) = self.scroll_element.take() {
            self.detached_from.set(Some(element));
        }
        self.target_window.set(None);
    }

    fn attach(self: &Rc<Self>, element: Element) {
        let window = page::default_view(page::owner_document(element));
        self.scroll_element.set(Some(element));
        self.target_window.set(Some(window));
        if !self.own_initial_offset.get() {
            self.scroll_offset.set(Some(element.scroll_top()));
        } else if same_element(self.detached_from.get(), Some(element))
            && self.scroll_offset.get().is_some()
        {
            let offset = element.scroll_top();
            if self
                .last_seen_offset
                .get()
                .is_some_and(|seen| (offset - seen).abs() > 1.0)
            {
                self.scroll_offset.set(Some(offset));
            }
        }
        self.detached_from.set(None);
        let this = Rc::clone(self);
        let unsubscribe = observe_element_rect(element, move |rect| {
            this.scroll_rect.set(Some(rect));
            this.maybe_notify();
        });
        self.unsubs.borrow_mut().push(unsubscribe);
        let this = Rc::clone(self);
        let reset_delay = self.options.borrow().is_scrolling_reset_delay;
        let unsubscribe =
            observe_element_offset(element, window, reset_delay, move |offset, is_scrolling| {
                this.on_element_offset(offset, is_scrolling);
            });
        self.unsubs.borrow_mut().push(unsubscribe);
        let unsubscribe = self.observe_touch(element);
        self.unsubs.borrow_mut().push(unsubscribe);
        self.scroll_to_offset(self.get_scroll_offset());
        self.read_trailing(self.element_max_scroll_offset());
        self.maybe_notify();
    }

    pub fn will_update(self: &Rc<Self>) {
        let options = self.options();
        let element = if options.enabled {
            (options.get_scroll_element)()
        } else {
            None
        };
        if !same_element(self.scroll_element.get(), element) {
            self.cleanup();
            let Some(element) = element else {
                self.maybe_notify();
                return;
            };
            self.attach(element);
        }
        self.reset_unscrollable_offset();
    }

    /// The item as the caller of the predicate may see it: pending resizes make the cached one
    /// stale.
    fn callback_item(&self, index: usize, key: usize, start: f64, size: f64) -> Rc<VirtualItem> {
        let cached = self.measurements_cache.borrow().item_at(index);
        if cached.start == start && cached.size == size {
            return cached;
        }
        Rc::new(VirtualItem {
            index,
            key,
            start,
            size,
            end: start + size,
            lane: cached.lane,
        })
    }

    pub fn resize_item(&self, index: usize, size: f64) {
        if index >= self.options.borrow().count {
            return;
        }
        if !self.is_built_with_current_options() || !self.only_pending_resizes_since_build() {
            self.get_measurements();
        }
        let get_item_key = self.options.borrow().get_item_key;
        let key = get_item_key(index);
        let (item_start, flat_size) = self.measurements_cache.borrow().row(index);
        let measured = self.item_size_cache.borrow().get(&key).copied();
        let item_size = measured.unwrap_or(flat_size);
        let delta = size - item_size;
        if delta != 0.0 {
            let offset = self.get_scroll_offset();
            let should_adjust_by_default = if measured.is_some() {
                item_start + item_size <= offset
                    && self.scroll_direction.get() != Direction::Backward
            } else {
                item_start < offset
            };
            let predicate = self
                .should_adjust_scroll_position_on_item_size_change
                .borrow()
                .clone();
            let should_adjust = predicate.map_or(should_adjust_by_default, |predicate| {
                predicate(
                    &self.callback_item(index, key, item_start, item_size),
                    delta,
                    self,
                )
            });
            if self.pending_min.get().is_none_or(|min| index < min) {
                self.pending_min.set(Some(index));
            }
            self.item_size_cache.borrow_mut().insert(key, size);
            self.item_size_cache_version
                .set(self.item_size_cache_version.get() + 1);
            self.pending_resizes.borrow_mut().push(Resize {
                index,
                delta,
                lane: 0,
            });
            assert!(
                !should_adjust,
                "moving the scroll position with a resized row is outside this port"
            );
            self.notify(false);
        } else if measured.is_none() {
            self.item_size_cache.borrow_mut().insert(key, size);
        }
    }

    fn get_offset_for_alignment(&self, to_offset: f64, align: Align, item_size: f64) -> f64 {
        if self.scroll_element.get().is_none() {
            return 0.0;
        }
        let (size, offset) = (self.get_size(), self.get_scroll_offset());
        let edge = match align {
            Align::Auto if to_offset >= offset + size => Align::End,
            Align::Auto => Align::Start,
            edge => edge,
        };
        let target = match edge {
            Align::Center => to_offset + (item_size - size) / 2.0,
            Align::End => to_offset - size,
            Align::Start | Align::Auto => to_offset,
        };
        self.get_max_scroll_offset().min(target).max(0.0)
    }

    fn clamp_index(&self, index: usize) -> usize {
        index.min(self.options.borrow().count.saturating_sub(1))
    }

    /// The edge of the viewport an item is past; none for an item in view or one that fills it.
    fn get_auto_edge(&self, index: usize) -> Option<Align> {
        let measurements = self.get_measurements();
        if measurements.len == 0 {
            return None;
        }
        let item = measurements.item_at(self.clamp_index(index));
        let (size, offset) = (self.get_size(), self.get_scroll_offset());
        let options = self.options.borrow();
        let view_start = offset + options.scroll_padding_start;
        let view_end = offset + size - options.scroll_padding_end;
        let is_larger = size > 0.0 && item.size > view_end - view_start;
        if is_larger && item.start <= view_start && item.end >= view_end {
            None
        } else if item.end >= view_end {
            Some(Align::End)
        } else if item.start <= view_start {
            Some(Align::Start)
        } else {
            None
        }
    }

    pub fn get_offset_for_index(&self, index: usize, align: Align) -> Option<(f64, Align)> {
        let auto_edge = if align == Align::Auto {
            self.get_auto_edge(index)
        } else {
            None
        };
        let index = self.clamp_index(index);
        let (size, offset) = (self.get_size(), self.get_scroll_offset());
        let measurements = self.get_measurements();
        if measurements.len == 0 {
            return None;
        }
        let item = measurements.item_at(index);
        let options = self.options();
        let edge = if align == Align::Auto {
            let Some(edge) = auto_edge else {
                return Some((offset, align));
            };
            let room = size - options.scroll_padding_start - options.scroll_padding_end;
            if edge == Align::End && (size <= 0.0 || item.size <= room) {
                Align::End
            } else {
                Align::Start
            }
        } else {
            align
        };
        if edge == Align::End && index == options.count - 1 {
            let max_offset = self.get_max_scroll_offset();
            let own_end = item.end + options.scroll_padding_end - size;
            let end =
                (max_offset - options.padding_end + options.scroll_padding_end).min(max_offset);
            let to_offset = if end + options.scroll_padding_start >= item.end {
                own_end
            } else {
                end
            };
            return Some((to_offset.min(max_offset).max(0.0), edge));
        }
        let to_offset = if edge == Align::End {
            item.end + options.scroll_padding_end
        } else {
            item.start - options.scroll_padding_start
        };
        Some((
            self.get_offset_for_alignment(to_offset, edge, item.size),
            edge,
        ))
    }

    pub fn measure(&self) {
        self.pending_min.set(None);
        self.item_size_cache.borrow_mut().clear();
        self.item_size_cache_version
            .set(self.item_size_cache_version.get() + 1);
        self.notify(false);
    }
}

fn same_element(a: Option<Element>, b: Option<Element>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => a.as_value().strictly_equals(b.as_value()),
        (None, None) => true,
        _ => false,
    }
}

fn observe_element_rect(element: Element, on_rect: impl Fn(Rect) + 'static) -> Box<dyn FnOnce()> {
    let read = JsFn::new(move || {
        let (width, height) = (element.client_width(), element.client_height());
        on_rect(Rect {
            width: (width + 0.5).floor(),
            height: (height + 0.5).floor(),
        });
    });
    read.call0();
    let observer = ResizeObserver::new(read);
    let options = JsObject::new();
    options.set("box", "content-box");
    observer.observe(element, options.as_value());
    Box::new(move || observer.unobserve(element))
}

fn observe_element_offset(
    element: Element,
    window: Window,
    reset_delay: i32,
    on_offset: impl Fn(f64, bool) + 'static,
) -> Box<dyn FnOnce()> {
    let on_offset = Rc::new(on_offset);
    let timer = Rc::new(Cell::new(JsValue::undefined()));
    let reset = {
        let on_offset = Rc::clone(&on_offset);
        JsFn::new(move || on_offset(element.scroll_top(), false))
    };
    let handler = {
        let timer = Rc::clone(&timer);
        JsFn::new(move || {
            let offset = element.scroll_top();
            page::clear_timeout(window, timer.get());
            timer.set(JsValue::erase(page::set_timeout(
                window,
                reset,
                reset_delay,
            )));
            on_offset(offset, true);
        })
    };
    let options = JsObject::new();
    options.set("passive", true);
    page::add_event_listener(element, "scroll", handler, options.as_value());
    Box::new(move || {
        page::remove_event_listener(element, "scroll", handler);
        page::clear_timeout(window, timer.get());
    })
}
