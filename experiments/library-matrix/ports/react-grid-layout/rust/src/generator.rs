//! The random tiles of program.mjs and their geometry.

use std::rc::Rc;

use crate::constraints::{InvalidStep, SnapToGrid};
use crate::model::{DataGrid, Handle, Item, LayoutItem, Limits};
use crate::random::Mulberry32;
use crate::Input;

const TITLES: [&str; 8] = [
    "Revenue",
    "Größe",
    "売上",
    "Traffic 📈",
    "Обзор",
    "Errors & <alerts>",
    "Latency",
    "Café",
];

#[derive(Clone)]
pub struct TileData {
    pub id: Rc<str>,
    pub title: String,
    pub text: String,
    pub color: String,
    pub grid: Option<DataGrid>,
}

pub struct Generator {
    random: Mulberry32,
    prefix: String,
    /// Percentages of the items.
    statics: usize,
    variety: usize,
    wild: bool,
    fractions: bool,
}

/// About as many rows as a full grid of these tiles has.
pub fn rows_for(count: usize, cols: usize) -> usize {
    1 + count * 5 / cols
}

impl Generator {
    pub fn new(input: &Input) -> Self {
        Self {
            random: Mulberry32::new(input.seed.wrapping_add(input.salt)),
            prefix: input.prefix.clone(),
            statics: input.statics,
            variety: input.variety,
            wild: input.wild,
            fractions: input.fractions,
        }
    }

    fn pick(&mut self, n: usize) -> usize {
        self.random.below(n)
    }

    pub fn value(&mut self) -> String {
        format!("Value {}", self.pick(1000))
    }

    pub fn tile(&mut self, n: usize) -> TileData {
        let title = format!("{} {n}", TITLES[self.pick(TITLES.len())]);
        let text = self.value();
        let (r, g, b) = (self.pick(256), self.pick(256), self.pick(256));
        TileData {
            id: format!("{}{n}", self.prefix).into(),
            title,
            text,
            color: format!("rgb({r}, {g}, {b})"),
            grid: None,
        }
    }

    pub fn item(&mut self, i: &Rc<str>, cols: usize, rows: usize) -> LayoutItem {
        let w = cols.min(1 + self.pick(4));
        let x = self.pick(cols - w + 1);
        let y = self.pick(rows);
        let h = 1 + self.pick(3);
        let mut item = LayoutItem::new(Rc::clone(i), x as f64, y as f64, w as f64, h as f64);
        item.is_static = self.pick(100) < self.statics;
        if self.pick(100) < self.variety {
            self.vary(&mut item);
        }
        if self.wild {
            self.distort(&mut item, cols);
        }
        if self.fractions {
            for side in [&item.x, &item.y, &item.h] {
                side.set(side.get() + self.pick(4) as f64 / 4.0);
            }
        }
        item
    }

    fn vary(&mut self, item: &mut LayoutItem) {
        match self.pick(8) {
            0 => {
                item.limits.min_w = Some(2.0);
                item.limits.max_w = Some(5.0);
            }
            1 => {
                item.limits.min_h = Some(2.0);
                item.limits.max_h = Some(4.0);
            }
            2 => item.is_draggable = Some(false),
            3 => item.is_resizable = Some(false),
            4 => item.resize_handles = Some(Rc::new(vec![Handle::E, Handle::Sw])),
            5 => {
                let snap: Result<SnapToGrid, InvalidStep> = SnapToGrid::new(2.0, 1.0);
                item.constraints = Some(Rc::new([Rc::new(snap.expect("the steps are positive"))]));
            }
            6 => item.is_bounded = Some(false),
            _ => {
                item.is_static = true;
                item.is_draggable = Some(true);
            }
        }
    }

    fn distort(&mut self, item: &mut LayoutItem, cols: usize) {
        match self.pick(8) {
            0 => item.x.set(-3.0),
            1 => item.w.set((cols + 4) as f64),
            2 => item.y.set(f64::INFINITY),
            3 => item.h.set(0.0),
            4 => {
                item.x.set(f64::NAN);
                item.w.set(f64::NEG_INFINITY);
            }
            5 => {
                item.limits = Limits {
                    min_w: Some(6.0),
                    max_w: Some(3.0),
                    ..item.limits
                }
            }
            6 => {
                item.y.set(-2.0);
                item.limits.max_h = Some(0.0);
            }
            _ => {}
        }
    }

    pub fn layout(&mut self, tiles: &[Rc<TileData>], cols: usize) -> Vec<Item> {
        let rows = rows_for(tiles.len(), cols);
        tiles
            .iter()
            .map(|tile| Rc::new(self.item(&tile.id, cols, rows)))
            .collect()
    }
}
