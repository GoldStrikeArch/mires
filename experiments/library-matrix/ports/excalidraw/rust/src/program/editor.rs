//! The pointer and menu actions of the editor over one scene, as in editor.mjs of the reference. Each
//! returns the elements it hit or changed.

use std::rc::Rc;

use mires::collections::HashSet;

use super::generator::{roundness_of, Generator, COLORS};
use super::random::Mulberry32;
use crate::element::{common_bounds, to_map, Element, ElementMap, Kind, StrokeStyle, Update};
use crate::geometry::Point;
use crate::gesture::drag::drag;
use crate::gesture::resize::{Handle, Options};
use crate::gesture::resize_many::resize;
use crate::gesture::rotate::rotate;
use crate::scene::zindex::{move_by_one, move_to_end, Direction};
use crate::scene::{elements_in_group, selected_elements, sync_moved, Scene, Selection};

const HIT_THRESHOLD: f64 = 10.0;

const HANDLES: [Handle; 8] = [
    Handle::N,
    Handle::S,
    Handle::E,
    Handle::W,
    Handle::Ne,
    Handle::Nw,
    Handle::Se,
    Handle::Sw,
];

type Elements = Vec<Rc<Element>>;

pub struct Editor {
    pub scene: Scene,
    random: Rc<Mulberry32>,
    generator: Generator,
    marquee: f64,
    moves: u32,
    selection: Selection,
    groups: u32,
}

fn ids_of(elements: &[Rc<Element>]) -> HashSet<String> {
    elements.iter().map(|element| element.id.clone()).collect()
}

impl Editor {
    pub fn new(
        scene: Scene,
        random: Rc<Mulberry32>,
        generator: Generator,
        marquee: f64,
        moves: u32,
    ) -> Editor {
        Editor {
            scene,
            random,
            generator,
            marquee,
            moves,
            selection: Selection::default(),
            groups: 0,
        }
    }

    fn select(&mut self, ids: HashSet<String>) {
        self.selection = Selection::of_elements(ids, self.scene.visible(), &self.selection);
    }

    pub fn clear_selection(&mut self) {
        self.select(HashSet::new());
    }

    pub fn selected(&self) -> Elements {
        selected_elements(self.scene.visible(), &self.selection.element_ids)
    }

    /// The selection, or a click on some element when there is none.
    fn grab(&mut self) -> Elements {
        if self.selected().is_empty() {
            let element = Rc::clone(self.random.pick(self.scene.visible()));
            self.select(ids_of(&[element]));
        }
        self.selected()
    }

    /// What pointer down keeps for the length of a gesture.
    fn originals(&self) -> ElementMap {
        self.scene
            .visible()
            .iter()
            .map(|element| (element.id.clone(), Rc::new(element.deep_copy())))
            .collect()
    }

    fn point_near_element(&self) -> Point {
        let random = &self.random;
        let anywhere = Point {
            x: random.next() * self.generator.spread,
            y: random.next() * self.generator.spread,
        };
        if random.is_one_in(4) {
            return anywhere;
        }
        let near = random.pick(self.scene.visible());
        Point {
            x: near.x.get() + (random.next() * 1.2 - 0.1) * near.width.get(),
            y: near.y.get() + (random.next() * 1.2 - 0.1) * near.height.get(),
        }
    }

    pub fn click(&mut self) -> Elements {
        let point = self.point_near_element();
        let hits: Elements = self
            .scene
            .visible()
            .iter()
            .filter(|element| element.is_hit(point, HIT_THRESHOLD))
            .cloned()
            .collect();
        let target = match &hits[..] {
            // A hit in the margin of the top element gives way to the one below it.
            [.., below, top] if !top.is_hit(point, HIT_THRESHOLD / 2.0) => Some(below),
            [.., top] => Some(top),
            [] => None,
        };
        let extend = self.random.is_one_in(3);
        if let Some(target) = target {
            let mut ids = if extend {
                HashSet::clone(&self.selection.element_ids)
            } else {
                HashSet::new()
            };
            ids.insert(target.id.clone());
            self.select(ids);
        } else if !extend {
            self.clear_selection();
        }
        hits
    }

    pub fn marquee(&mut self) -> Elements {
        let random = &self.random;
        let marquee = Element::new(crate::element::Options {
            id: "selection".to_owned(),
            kind: Kind::Selection,
            position: Point {
                x: random.next() * self.generator.spread,
                y: random.next() * self.generator.spread,
            },
            size: (random.next() * self.marquee, random.next() * self.marquee),
            angle: 0.0,
            background_color: "transparent".to_owned(),
            stroke_width: 2,
            stroke_style: StrokeStyle::Solid,
            roughness: 1,
            roundness: None,
            points: Vec::new(),
        });
        let outer = marquee.coords();
        let inside = self.scene.visible().iter().filter(|element| {
            let inner = element.bounds();
            outer.contains(inner.top_left()) && outer.contains(inner.bottom_right())
        });
        let ids = inside.map(|element| element.id.clone()).collect();
        self.select(ids);
        self.selected()
    }

    pub fn drag(&mut self) -> Elements {
        let elements = self.grab();
        let originals = self.originals();
        let grid_size = self.random.is_one_in(4).then_some(20.0);
        let mut offset = Point::ORIGIN;
        for _ in 0..self.moves {
            offset.x += (self.random.next() - 0.5) * 80.0;
            offset.y += (self.random.next() - 0.5) * 80.0;
            drag(&mut self.scene, &elements, &originals, offset, grid_size);
        }
        elements
    }

    fn transform(
        &mut self,
        apply: impl Fn(&mut Scene, &[Rc<Element>], &ElementMap, Point, Point, Options),
    ) -> Elements {
        let elements = self.grab();
        let originals = self.originals();
        let bounds = common_bounds(&elements);
        let center = bounds.top_left().center(bounds.bottom_right());
        let random = &self.random;
        let options = Options {
            discrete_angle: random.is_one_in(4),
            from_center: random.is_one_in(4),
            keep_ratio: random.is_one_in(3),
        };
        for _ in 0..self.moves {
            let pointer = Point {
                x: center.x + (random.next() - 0.5) * 600.0,
                y: center.y + (random.next() - 0.5) * 600.0,
            };
            apply(
                &mut self.scene,
                &elements,
                &originals,
                pointer,
                center,
                options,
            );
        }
        elements
    }

    pub fn resize(&mut self) -> Elements {
        let handle = *self.random.pick(&HANDLES);
        self.transform(|scene, elements, originals, pointer, _, options| {
            resize(scene, elements, originals, handle, pointer, options);
        })
    }

    pub fn rotate(&mut self) -> Elements {
        self.transform(rotate)
    }

    fn is_one_group(&self, elements: &[Rc<Element>]) -> bool {
        let [group_id] = &self.selection.selected_groups()[..] else {
            return false;
        };
        let members = ids_of(&elements_in_group(self.scene.elements(), group_id));
        elements.iter().all(|element| members.contains(&element.id))
    }

    pub fn group(&mut self) -> Elements {
        let elements = self.grab();
        if elements.len() < 2 || self.is_one_group(&elements) {
            return Vec::new();
        }
        let group_id = format!("g{}", self.groups);
        self.groups += 1;
        let chosen = ids_of(&elements);
        let grouped: Elements = self
            .scene
            .elements()
            .iter()
            .map(|element| {
                if !chosen.contains(&element.id) {
                    return Rc::clone(element);
                }
                let mut group_ids = element.group_ids.to_vec();
                group_ids.push(group_id.clone());
                element.with(Update {
                    group_ids: Some(Rc::new(group_ids)),
                    ..Update::default()
                })
            })
            .collect();
        // The group takes the place of its highest element.
        let members = elements_in_group(&grouped, &group_id);
        let last = grouped
            .iter()
            .rposition(|element| element.is_in_group(&group_id))
            .expect("the group has members");
        let before: Elements = grouped[..last]
            .iter()
            .filter(|element| !element.is_in_group(&group_id))
            .cloned()
            .collect();
        let reordered = [&before, &members, &grouped[last + 1..]].concat();
        sync_moved(&reordered, &to_map(&members));
        self.scene.replace_all(reordered);
        self.selection = self.selection.with_group(&group_id, self.scene.visible());
        self.selected()
    }

    pub fn ungroup(&mut self) -> Elements {
        if self.selection.selected_groups().is_empty() {
            return Vec::new();
        }
        let elements = self.selected();
        let next = self
            .scene
            .elements()
            .iter()
            .map(|element| {
                let group_ids: Vec<_> = element
                    .group_ids
                    .iter()
                    .filter(|id| !self.selection.has_group(id))
                    .cloned()
                    .collect();
                if group_ids.len() == element.group_ids.len() {
                    return Rc::clone(element);
                }
                element.with(Update {
                    group_ids: Some(Rc::new(group_ids)),
                    ..Update::default()
                })
            })
            .collect();
        self.scene.replace_all(next);
        self.select(HashSet::clone(&self.selection.element_ids));
        elements
    }

    pub fn reorder(&mut self) -> Elements {
        self.grab();
        let elements = self.scene.elements();
        let ids = &self.selection.element_ids;
        // One step is the common case: it is the one that makes the indices longer.
        let next = match self.random.below(6) {
            0 | 2 => move_by_one(elements, ids, Direction::Left),
            1 | 3 => move_by_one(elements, ids, Direction::Right),
            4 => move_to_end(elements, ids, Direction::Left),
            _ => move_to_end(elements, ids, Direction::Right),
        };
        self.scene.replace_all(next);
        self.selected()
    }

    pub fn create(&mut self) -> Elements {
        let element = self.generator.element();
        let above = match self.selected().first() {
            // Mostly right below the selection, which makes the indices longer; otherwise on top.
            Some(above) if !self.random.is_one_in(8) => self.scene.position_of(&above.id),
            _ => None,
        };
        match above {
            Some(position) => self.scene.insert_at(Rc::clone(&element), position),
            None => self.scene.insert(Rc::clone(&element)),
        }
        let created = vec![element];
        self.select(ids_of(&created));
        created
    }

    /// Replaces the selected elements by changed ones.
    fn update(&mut self, change: impl Fn(&Element) -> Update) {
        let ids = &self.selection.element_ids;
        let next = self
            .scene
            .elements()
            .iter()
            .map(|element| {
                if ids.contains(&element.id) {
                    element.with(change(element))
                } else {
                    Rc::clone(element)
                }
            })
            .collect();
        self.scene.replace_all(next);
    }

    pub fn restyle(&mut self) -> Elements {
        self.grab();
        match self.random.below(3) {
            0 => {
                let color = *self.random.pick(&COLORS);
                self.update(|_| Update {
                    background_color: Some(color.to_owned()),
                    ..Update::default()
                });
            }
            1 => {
                let stroke_width = 1 + self.random.below(4);
                self.update(|_| Update {
                    stroke_width: Some(stroke_width),
                    ..Update::default()
                });
            }
            _ => {
                let round = self.random.is_one_in(2);
                self.update(|element| Update {
                    roundness: Some(round.then(|| roundness_of(element.kind))),
                    ..Update::default()
                });
            }
        }
        self.selected()
    }

    pub fn remove(&mut self) -> Elements {
        let elements = self.grab();
        self.update(|_| Update {
            is_deleted: Some(true),
            ..Update::default()
        });
        self.clear_selection();
        elements
    }
}
