//! react-grid-layout and the program of libraries/react-grid-layout/program.mjs: the user of a
//! dashboard, who drags, resizes and edits at random through DOM events.

#![forbid(unsafe_code)]

mod collision;
mod collision_index;
mod compaction;
mod constraints;
mod dashboard;
mod dom;
mod drag;
mod draggable_core;
mod edge_scroll;
mod generator;
mod grid_item;
mod grid_layout;
mod lane_index;
mod model;
mod positions;
mod random;
mod react;
mod resizable;
mod shared;
mod state;
mod sync;

use std::rc::Rc;

use mires::{js_bindings, js_export, FromJs, JsArray, JsFn, JsValue};
use mires_react::prelude::*;
use mires_web::dom::{document, Element as DomElement, HtmlCollection};
use mires_web::events::Event;

use constraints::{
    default_constraints, AspectRatio, Constraint, Constraints, ContainerBounds, GridBounds,
    InvalidStep, MinMaxSize, SnapToGrid,
};
use dashboard::{count, AppHandle, AppState, Dashboard, Log, Pulse, PulseHandle, Setup};
use dom::{css_text, new_keyboard_event, new_mouse_event};
use generator::{rows_for, Generator, TileData};
use grid_layout::{DragConfig, GridConfig, GridHandlers, GridStep, ResizeConfig, StepHandler};
use model::{CompactType, Compactor, DataGrid, Direction, Handle, LayoutItem, Rect, Spacing};
use positions::{round, PositionStrategy};
use random::{Hash, Mulberry32};
use shared::Shared;

#[derive(Clone, FromJs)]
#[js(rename_all = "camelCase")]
pub struct Input {
    seed: i32,
    salt: i32,
    tiles: usize,
    columns: Vec<usize>,
    width: f64,
    row_height: f64,
    margin: Vec<f64>,
    padding: Option<Vec<f64>>,
    height: Option<f64>,
    compactors: Vec<String>,
    constraints: String,
    step: f64,
    strategy: String,
    rtl: bool,
    bounded: bool,
    scroll: bool,
    handles: usize,
    statics: usize,
    variety: usize,
    wild: bool,
    fractions: bool,
    prefix: String,
    ticks: usize,
    reach: usize,
    steps: usize,
    script: Vec<String>,
    stride: usize,
    detail: bool,
}

const KEYS: [&str; 4] = ["ArrowRight", "ArrowLeft", "ArrowDown", "ArrowUp"];
const HANDLES: [Handle; 8] = [
    Handle::Se,
    Handle::Sw,
    Handle::Ne,
    Handle::Nw,
    Handle::S,
    Handle::N,
    Handle::E,
    Handle::W,
];

js_bindings! {
    module = "react-dom";

    #[js(call = "flushSync")]
    fn react_flush_sync(callback: JsFn<(), ()>);
}

fn flush_sync(callback: impl FnOnce()) {
    JsFn::with_scoped_once(callback, react_flush_sync);
}

fn compactor_named(name: &str) -> Option<Shared<Compactor>> {
    let kind = match name.split('-').next() {
        Some("default") => return None,
        Some("vertical") => CompactType::Vertical,
        Some("horizontal") => CompactType::Horizontal,
        _ => CompactType::Free,
    };
    let compactor = Compactor::new(kind, name.ends_with("-overlap"), name.ends_with("-fixed"));
    Some(Shared::new(compactor))
}

fn constraints_named(name: &str, step: f64) -> Result<Constraints, InvalidStep> {
    let mut constraints: Vec<Rc<dyn Constraint>> = match name {
        "container" => vec![Rc::new(ContainerBounds), Rc::new(MinMaxSize)],
        "aspect" => vec![
            Rc::new(GridBounds),
            Rc::new(MinMaxSize),
            Rc::new(AspectRatio(4.0 / 3.0)),
        ],
        _ => default_constraints(),
    };
    if name == "snap" {
        constraints.push(Rc::new(SnapToGrid::new(step, 1.0)?));
    }
    Ok(constraints.into())
}

/// Counts how often an item is styled: once per item render and once per painted pointer move.
fn counting_strategy(name: &str, log: &Rc<Log>) -> PositionStrategy {
    let base = match name {
        "absolute" => PositionStrategy::absolute(),
        "scaled" => PositionStrategy::scaled(0.5),
        _ => PositionStrategy::transform(),
    };
    let (log, calc_style) = (Rc::clone(log), Rc::clone(&base.calc_style));
    PositionStrategy {
        calc_style: Rc::new(move |rect: Rect| {
            count(&log.styled);
            calc_style(rect)
        }),
        ..base
    }
}

fn step_listener(kind: i32, log: &Rc<Log>, hash: &Rc<Hash>) -> StepHandler {
    let (log, hash) = (Rc::clone(log), Rc::clone(hash));
    let add_item = |hash: &Hash, item: Option<&LayoutItem>| match item {
        Some(item) => hash.add_units([item.x.get(), item.y.get(), item.w.get(), item.h.get()]),
        None => hash.add_nothing(),
    };
    Rc::new(move |step: GridStep| {
        count(&log.events);
        hash.add(kind);
        hash.add(step.layout.len() as i32);
        add_item(&hash, step.before);
        add_item(&hash, step.after);
        match step.placeholder {
            Some(at) => hash.add_units([at.x, at.y, at.w, at.h]),
            None => hash.add_nothing(),
        }
    })
}

fn event_init(props: RestProps) -> JsValue {
    props
        .with("bubbles", true)
        .with("cancelable", true)
        .as_value()
}

fn child_at(children: HtmlCollection, index: usize) -> DomElement {
    children.get(index).expect("the index is in range")
}

struct Session {
    input: Input,
    random: Mulberry32,
    generator: Generator,
    hash: Rc<Hash>,
    log: Rc<Log>,
    next_tile: usize,
    cols: usize,
    mode: usize,
    out: JsArray<JsValue>,
    app: AppHandle,
    pulse: PulseHandle,
    host: DomElement,
}

impl Session {
    fn new(input: Input) -> Self {
        Self {
            random: Mulberry32::new(input.seed),
            generator: Generator::new(&input),
            hash: Rc::default(),
            log: Rc::default(),
            next_tile: input.tiles,
            cols: input.columns[0],
            mode: 0,
            out: JsArray::new(),
            app: Rc::default(),
            pulse: Rc::default(),
            host: document().create_element("div"),
            input,
        }
    }

    fn setup(&mut self, constraints: Constraints) -> Setup {
        let input = &self.input;
        let spacing = |values: &Vec<f64>| {
            Shared::new(Spacing {
                x: values[0],
                y: values[1],
            })
        };
        let listen = |kind| step_listener(kind, &self.log, &self.hash);
        let mut style = vec![("position", "relative".to_owned())];
        if let Some(height) = input.height {
            style.push(("height", format!("{height}px")));
        }
        let tiles: Vec<_> = (0..input.tiles)
            .map(|n| Rc::new(self.generator.tile(n)))
            .collect();
        Setup {
            layout: Shared::new(self.generator.layout(&tiles, self.cols)),
            tiles: Shared::new(tiles),
            cols: self.cols as f64,
            width: input.width,
            compactor: compactor_named(&input.compactors[0]),
            constraints,
            log: Rc::clone(&self.log),
            auto_size: input.height.is_none(),
            style,
            grid: GridConfig {
                row_height: Some(input.row_height),
                margin: Some(spacing(&input.margin)),
                container_padding: input.padding.as_ref().map(spacing),
                direction: Some(if input.rtl {
                    Direction::Rtl
                } else {
                    Direction::Ltr
                }),
                ..GridConfig::default()
            },
            drag: Shared::new(DragConfig {
                bounded: Some(input.bounded),
                ..DragConfig::default()
            }),
            resize: Shared::new(ResizeConfig {
                handles: Some(Rc::new(HANDLES[..input.handles].to_vec())),
                ..ResizeConfig::default()
            }),
            strategy: counting_strategy(&input.strategy, &self.log),
            handlers: Shared::new(GridHandlers {
                on_drag_start: listen(1),
                on_drag: listen(2),
                on_drag_stop: listen(3),
                on_resize_start: listen(4),
                on_resize: listen(5),
                on_resize_stop: listen(6),
            }),
        }
    }

    fn run(mut self, constraints: Constraints) -> JsArray<JsValue> {
        let overflow = if self.input.scroll { "auto" } else { "visible" };
        let scale = if self.input.strategy == "scaled" {
            "; transform: scale(0.5); transform-origin: 0px 0px"
        } else {
            ""
        };
        self.host.style().set_css_text(&format!(
            "position: absolute; left: 0px; top: 0px; white-space: nowrap; overflow: {overflow}{scale}"
        ));
        document()
            .body()
            .expect("a page has a body")
            .append_element(self.host);
        let setup = Shared::new(self.setup(constraints));
        let root = create_root(self.host);
        flush_sync(|| {
            root.render(rsx! {
                <>
                    <Dashboard setup={setup} app={Rc::clone(&self.app)} />
                    <Pulse pulse={Rc::clone(&self.pulse)} />
                </>
            });
        });
        self.settle();
        self.look("mount");
        for n in 0..self.input.steps {
            let op = self.input.script[n % self.input.script.len()].clone();
            self.step(&op);
            self.look(&op);
        }
        flush_sync(|| root.unmount());
        self.host.remove();
        self.out
    }

    fn app(&self) -> AppState {
        self.app
            .borrow()
            .clone()
            .expect("the dashboard has rendered")
    }

    fn grid(&self) -> DomElement {
        child_at(self.host.children(), 0)
    }

    fn settle(&self) {
        for _ in 0..2 {
            let pulse = self.pulse.get().expect("the pulse has rendered");
            flush_sync(|| pulse.update(|count| count + 1));
        }
    }

    fn edit(&self, change: impl FnOnce()) {
        flush_sync(change);
        self.settle();
    }

    fn look(&mut self, op: &str) {
        let state = self.app();
        self.hash.add_layout(&state.layout);
        let items = self.grid().children();
        for n in (0..items.len()).step_by(self.input.stride) {
            self.hash.add_js_text(css_text(child_at(items, n).style()));
        }
        let mut row = JsArray::<JsValue>::new();
        row.push(op.into());
        row.push(state.tiles.len().into());
        row.push(state.layout.len().into());
        row.push(items.len().into());
        row.push(self.grid().style().get_property("height").as_str().into());
        for counter in [
            &self.log.tiles,
            &self.log.styled,
            &self.log.changes,
            &self.log.events,
        ] {
            row.push(counter.get().into());
        }
        row.push(self.hash.value().into());
        self.out.push(row.as_value());
        if self.input.detail {
            self.out.push(self.host.inner_html().as_str().into());
        }
    }

    fn send(target: DomElement, event: Event) {
        flush_sync(|| {
            target.dispatch_event(event);
        });
    }

    fn send_mouse(target: DomElement, kind: &str, x: f64, y: f64) {
        let init = RestProps::new()
            .with("button", 0)
            .with("clientX", x)
            .with("clientY", y);
        Self::send(target, new_mouse_event(kind, event_init(init)));
    }

    /// Presses at a point of `target`, moves the pointer in one general direction and releases it.
    fn gesture(&mut self, tile: DomElement, target: DomElement, across: f64, down: f64) {
        let rect = target.bounding_client_rect();
        let mut x = round(rect.left() + rect.width() * across);
        let mut y = round(rect.top() + rect.height() * down);
        let reach = self.input.reach;
        let mut velocity = || self.random.below(2 * reach + 1) as f64 - reach as f64;
        let (velocity_x, velocity_y) = (velocity(), velocity());
        Self::send_mouse(target, "mousedown", x, y);
        for _ in 0..self.input.ticks {
            x += velocity_x + self.random.below(9) as f64 - 4.0;
            y += velocity_y + self.random.below(9) as f64 - 4.0;
            Self::send_mouse(target, "mousemove", x, y);
            self.hash.add_js_text(css_text(tile.style()));
            let items = self.grid().children();
            self.hash
                .add_js_text(css_text(child_at(items, items.len() - 1).style()));
        }
        Self::send_mouse(target, "mouseup", x, y);
        self.settle();
    }

    fn random_tile(&mut self) -> DomElement {
        let tiles = self.grid().children();
        child_at(tiles, self.random.below(tiles.len()))
    }

    fn random_handle(&mut self, tile: DomElement) -> Option<DomElement> {
        let handles = tile.query_selector_all(".react-resizable-handle");
        match handles.len() {
            0 => None,
            count => handles.get(self.random.below(count)),
        }
    }

    fn step(&mut self, op: &str) {
        let state = self.app();
        let (tiles, layout) = (&state.tiles, &state.layout);
        match op {
            "drag" if !tiles.is_empty() => {
                let tile = self.random_tile();
                let (across, down) = (self.random.next(), self.random.next());
                self.gesture(tile, child_at(tile.children(), 0), across, down);
            }
            "resize" if !tiles.is_empty() => {
                let tile = self.random_tile();
                if let Some(handle) = self.random_handle(tile) {
                    self.gesture(tile, handle, 0.5, 0.5);
                }
            }
            "key" if !tiles.is_empty() => {
                let tile = self.random_tile();
                if let Some(handle) = self.random_handle(tile) {
                    let init = RestProps::new().with("key", KEYS[self.random.below(KEYS.len())]);
                    Self::send(handle, new_keyboard_event("keydown", event_init(init)));
                    self.settle();
                }
            }
            "add" => self.add(&state),
            "remove" if !tiles.is_empty() => {
                let id = Rc::clone(&tiles[self.random.below(tiles.len())].id);
                self.edit(|| {
                    state.set_tiles.update(move |tiles| {
                        Shared::new(tiles.iter().filter(|tile| tile.id != id).cloned().collect())
                    });
                });
            }
            "rename" if !tiles.is_empty() => {
                let id = Rc::clone(&tiles[self.random.below(tiles.len())].id);
                let text = self.generator.value();
                let rename = move |tile: &Rc<TileData>| match tile {
                    tile if tile.id == id => Rc::new(TileData {
                        text: text.clone(),
                        ..TileData::clone(tile)
                    }),
                    tile => Rc::clone(tile),
                };
                self.edit(|| {
                    state
                        .set_tiles
                        .update(move |tiles| Shared::new(tiles.iter().map(&rename).collect()));
                });
            }
            "static" if !layout.is_empty() => {
                let i = Rc::clone(&layout[self.random.below(layout.len())].i);
                let toggle = move |item: &Rc<LayoutItem>| match item {
                    item if item.i == i => Rc::new(LayoutItem {
                        is_static: !item.is_static,
                        ..LayoutItem::clone(item)
                    }),
                    item => Rc::clone(item),
                };
                self.edit(|| {
                    state
                        .set_layout
                        .update(move |layout| Shared::new(layout.iter().map(&toggle).collect()));
                });
            }
            "load" => {
                let layout = Shared::new(self.generator.layout(tiles, self.cols));
                self.edit(|| state.set_layout.set(layout));
            }
            "cols" => {
                self.cols = self.input.columns[self.random.below(self.input.columns.len())];
                let cols = self.cols as f64;
                self.edit(|| state.set_cols.set(cols));
            }
            "width" => {
                let width = self.input.width - 40.0 * self.random.below(6) as f64;
                self.edit(|| state.set_width.set(width));
            }
            "compactor" => {
                self.mode = (self.mode + 1) % self.input.compactors.len();
                let compactor = compactor_named(&self.input.compactors[self.mode]);
                self.edit(|| state.set_compactor.set(compactor));
            }
            _ => {}
        }
    }

    fn add(&mut self, state: &AppState) {
        let mut tile = self.generator.tile(self.next_tile);
        self.next_tile += 1;
        let kind = self.random.below(3);
        if kind == 1 {
            let item =
                self.generator
                    .item(&tile.id, self.cols, rows_for(state.tiles.len(), self.cols));
            tile.grid = Some(DataGrid {
                x: item.x.get(),
                y: item.y.get(),
                w: item.w.get(),
                h: item.h.get(),
                min_w: Some(1.0),
                max_w: Some(6.0),
                min_h: None,
                max_h: Some(4.0),
            });
        }
        let below = (kind == 2).then(|| {
            let item = self.generator.item(&tile.id, self.cols, 1);
            Rc::new(item.with_geometry(0.0, f64::INFINITY, item.w.get(), item.h.get()))
        });
        let tile = Rc::new(tile);
        self.edit(|| {
            state.set_tiles.update(move |tiles| {
                let mut tiles = tiles.to_vec();
                tiles.push(Rc::clone(&tile));
                Shared::new(tiles)
            });
            if let Some(item) = below {
                state.set_layout.update(move |layout| {
                    let mut layout = layout.to_vec();
                    layout.push(Rc::clone(&item));
                    Shared::new(layout)
                });
            }
        });
    }
}

#[js_export]
pub fn matrix_run(input: Input) -> JsValue {
    match constraints_named(&input.constraints, input.step) {
        Ok(constraints) => Session::new(input).run(constraints).as_value(),
        Err(error) => {
            let mut row = JsArray::<JsValue>::new();
            row.push("error".into());
            row.push(error.to_string().as_str().into());
            let mut out = JsArray::<JsValue>::new();
            out.push(row.as_value());
            out.as_value()
        }
    }
}
