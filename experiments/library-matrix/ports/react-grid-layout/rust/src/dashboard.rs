//! The application of program.mjs: random tiles in a controlled GridLayout.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use mires::ToJs;
use mires_react::prelude::*;

use crate::constraints::Constraints;
use crate::generator::TileData;
use crate::grid_layout::{
    DragConfig, GridConfig, GridHandlers, GridLayout, GridOptions, ResizeConfig,
};
use crate::model::{Compactor, Layout};
use crate::positions::PositionStrategy;
use crate::shared::Shared;
use crate::state::{use_state, SetState};

pub type Tiles = Shared<Vec<Rc<TileData>>>;

/// What the rows report: tile renders, styled items, layout changes and gesture events.
#[derive(Default)]
pub struct Log {
    pub tiles: Cell<i32>,
    pub styled: Cell<i32>,
    pub changes: Cell<i32>,
    pub events: Cell<i32>,
}

pub fn count(counter: &Cell<i32>) {
    counter.set(counter.get() + 1);
}

pub struct Setup {
    pub tiles: Tiles,
    pub layout: Layout,
    pub cols: f64,
    pub width: f64,
    pub compactor: Option<Shared<Compactor>>,
    pub constraints: Constraints,
    pub log: Rc<Log>,
    pub auto_size: bool,
    pub style: Vec<(&'static str, String)>,
    pub grid: GridConfig,
    pub drag: Shared<DragConfig>,
    pub resize: Shared<ResizeConfig>,
    pub strategy: PositionStrategy,
    pub handlers: Shared<GridHandlers>,
}

/// The state of the latest render, for the user that the program plays.
#[derive(Clone)]
pub struct AppState {
    pub tiles: Tiles,
    pub layout: Layout,
    pub set_tiles: SetState<Tiles>,
    pub set_layout: SetState<Layout>,
    pub set_cols: SetState<f64>,
    pub set_width: SetState<f64>,
    pub set_compactor: SetState<Option<Shared<Compactor>>>,
}

pub type AppHandle = Rc<RefCell<Option<AppState>>>;

#[component(render = "react", no_memo)]
fn Tile(tile: Rc<TileData>, log: Rc<Log>) -> Element {
    count(&log.tiles);
    rsx! {
        <>
            <h3>{tile.title.as_str()}</h3>
            <p>{tile.text.as_str()}</p>
        </>
    }
}

#[component(render = "react", no_memo)]
pub fn Dashboard(setup: Shared<Setup>, app: AppHandle) -> Element {
    let initial = setup.clone();
    let (tiles, set_tiles) = use_state(move || initial.tiles.clone());
    let initial = setup.clone();
    let (layout, set_layout) = use_state(move || initial.layout.clone());
    let (cols, set_cols) = use_state({
        let cols = setup.cols;
        move || cols
    });
    let (width, set_width) = use_state({
        let width = setup.width;
        move || width
    });
    let initial = setup.clone();
    let (compactor, set_compactor) = use_state(move || initial.compactor.clone());
    app.replace(Some(AppState {
        tiles: tiles.clone(),
        layout: layout.clone(),
        set_tiles,
        set_layout,
        set_cols,
        set_width,
        set_compactor,
    }));
    let grid = setup.grid.clone();
    let grid = use_memo(
        move || {
            Shared::new(GridConfig {
                cols: Some(cols),
                ..grid.clone()
            })
        },
        (&setup, cols),
    );
    let log = Rc::clone(&setup.log);
    let on_layout_change = use_callback(
        move |next: Layout| {
            count(&log.changes);
            set_layout.set(next);
        },
        (&setup,),
    );
    let log = Rc::clone(&setup.log);
    let shown = tiles.clone();
    let children = use_memo(
        move || {
            let tile = |tile: &Rc<TileData>| {
                rsx! {
                    <div
                        key={&*tile.id}
                        class="tile"
                        style={Style::new().set("backgroundColor", tile.color.as_str())}
                        data-grid={tile.grid.map(|grid| grid.to_js())}
                    >
                        <Tile tile={Rc::clone(tile)} log={Rc::clone(&log)} />
                    </div>
                }
            };
            shown.iter().map(tile).collect::<ReactNode>()
        },
        (&tiles, &setup),
    );
    let options = GridOptions {
        width,
        layout,
        grid: grid.get(),
        drag: setup.drag.clone(),
        resize: setup.resize.clone(),
        strategy: setup.strategy.clone(),
        constraints: Rc::clone(&setup.constraints),
        compactor,
        auto_size: setup.auto_size,
        class_name: "dashboard",
        style: setup.style.clone(),
        on_layout_change,
        handlers: setup.handlers.clone(),
        children: children.get(),
    };
    rsx! { <GridLayout options={options} /> }
}

pub type PulseHandle = Rc<Cell<Option<SetState<i32>>>>;

/// An update that takes the ones waiting from passive effects along.
#[component(render = "react", no_memo)]
pub fn Pulse(pulse: PulseHandle) -> Element {
    let (_, set_count) = use_state(|| 0);
    pulse.set(Some(set_count));
    rsx! { <></> }
}
