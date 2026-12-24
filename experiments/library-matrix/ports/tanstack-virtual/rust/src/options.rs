use std::rc::Rc;

use mires_web::dom::Element;

use crate::virtualizer::Virtualizer;

pub struct VirtualItem {
    pub index: usize,
    pub key: usize,
    pub start: f64,
    pub size: f64,
    pub end: f64,
    pub lane: usize,
}

#[derive(Clone, Copy, PartialEq)]
pub struct Range {
    pub start_index: usize,
    pub end_index: usize,
}

pub struct Extent {
    pub range: Range,
    pub overscan: usize,
    pub count: usize,
    pub lanes: usize,
}

#[derive(Clone, Copy)]
pub struct Rect {
    pub width: f64,
    pub height: f64,
}

#[derive(Clone, Copy, PartialEq)]
#[expect(dead_code, reason = "one lane never uses the measured mode")]
pub enum LaneAssignmentMode {
    Estimate,
    Measured,
}

pub type KeyExtractor = fn(usize) -> usize;
pub type RangeExtractor = fn(&Extent) -> Vec<usize>;
pub type OnChange = Rc<dyn Fn(&Virtualizer, bool)>;

/// What the caller passes on every render.
#[derive(Clone)]
pub struct Config {
    pub count: usize,
    pub get_scroll_element: Rc<dyn Fn() -> Option<Element>>,
    pub estimate_size: Rc<dyn Fn(usize) -> f64>,
    pub overscan: Option<usize>,
    pub initial_offset: Option<f64>,
    pub on_change: Option<OnChange>,
}

/// The defaults of virtual-core with the caller's options.
pub struct Options {
    pub count: usize,
    pub get_scroll_element: Rc<dyn Fn() -> Option<Element>>,
    pub estimate_size: Rc<dyn Fn(usize) -> f64>,
    pub initial_offset: f64,
    pub overscan: usize,
    pub padding_start: f64,
    pub padding_end: f64,
    pub scroll_padding_start: f64,
    pub scroll_padding_end: f64,
    pub get_item_key: KeyExtractor,
    pub range_extractor: RangeExtractor,
    pub on_change: Option<OnChange>,
    pub initial_rect: Rect,
    pub scroll_margin: f64,
    pub gap: f64,
    pub lanes: usize,
    pub is_scrolling_reset_delay: i32,
    pub enabled: bool,
    pub lane_assignment_mode: LaneAssignmentMode,
}

impl Options {
    pub fn new(config: &Config) -> Self {
        Self {
            count: config.count,
            get_scroll_element: Rc::clone(&config.get_scroll_element),
            estimate_size: Rc::clone(&config.estimate_size),
            initial_offset: config.initial_offset.unwrap_or(0.0),
            overscan: config.overscan.unwrap_or(1),
            padding_start: 0.0,
            padding_end: 0.0,
            scroll_padding_start: 0.0,
            scroll_padding_end: 0.0,
            get_item_key: default_key_extractor,
            range_extractor: default_range_extractor,
            on_change: config.on_change.clone(),
            initial_rect: Rect {
                width: 0.0,
                height: 0.0,
            },
            scroll_margin: 0.0,
            gap: 0.0,
            lanes: 1,
            is_scrolling_reset_delay: 150,
            enabled: true,
            lane_assignment_mode: LaneAssignmentMode::Estimate,
        }
    }
}

fn default_key_extractor(index: usize) -> usize {
    index
}

fn default_range_extractor(extent: &Extent) -> Vec<usize> {
    let overscan = extent.overscan * extent.lanes.max(1);
    let start = extent.range.start_index.saturating_sub(overscan);
    let end = (extent.range.end_index + overscan).min(extent.count - 1);
    (start..=end).collect()
}
