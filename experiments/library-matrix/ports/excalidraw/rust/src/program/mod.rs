//! The seeded program of libraries/excalidraw/program.mjs.

mod editor;
mod generator;
mod hash;
mod output;
mod random;

use std::rc::Rc;

use mires::FromJs;

use crate::element::{common_bounds, random as package_random, Element};
use crate::history::History;
use crate::scene::Scene;
use editor::Editor;
use generator::Generator;
use output::describe;
pub use output::Output;
use random::Mulberry32;

/// One input of the corpus.
#[derive(FromJs)]
pub struct Input {
    pub seed: i32,
    pub shapes: u32,
    pub steps: u32,
    pub spread: f64,
    pub marquee: f64,
    pub moves: u32,
    pub prefix: String,
    pub weights: Vec<u32>,
    pub detail: bool,
}

#[derive(Clone, Copy)]
enum Action {
    Click,
    Marquee,
    Drag,
    Resize,
    Rotate,
    Group,
    Ungroup,
    Reorder,
    Create,
    Restyle,
    Remove,
    Undo,
    Redo,
}

/// In the order of the weights.
const ACTIONS: [Action; 13] = [
    Action::Click,
    Action::Marquee,
    Action::Drag,
    Action::Resize,
    Action::Rotate,
    Action::Group,
    Action::Ungroup,
    Action::Reorder,
    Action::Create,
    Action::Restyle,
    Action::Remove,
    Action::Undo,
    Action::Redo,
];

fn next_action(random: &Mulberry32, weights: &[u32]) -> Action {
    let mut rest = random.below(weights.iter().sum());
    for (action, &weight) in ACTIONS.into_iter().zip(weights) {
        if rest < weight {
            return action;
        }
        rest -= weight;
    }
    unreachable!("the rest is less than the sum of the weights")
}

/// Runs one action and returns the elements that it hit or changed.
fn perform(action: Action, editor: &mut Editor, history: &mut History) -> Vec<Rc<Element>> {
    let has_travelled = match action {
        Action::Undo => history.undo(&mut editor.scene),
        Action::Redo => history.redo(&mut editor.scene),
        Action::Create => {
            let elements = editor.create();
            history.record(&editor.scene);
            return elements;
        }
        _ if editor.scene.visible().is_empty() => return Vec::new(),
        Action::Click => return editor.click(),
        Action::Marquee => return editor.marquee(),
        _ => {
            let elements = match action {
                Action::Drag => editor.drag(),
                Action::Resize => editor.resize(),
                Action::Rotate => editor.rotate(),
                Action::Group => editor.group(),
                Action::Ungroup => editor.ungroup(),
                Action::Reorder => editor.reorder(),
                Action::Restyle => editor.restyle(),
                _ => editor.remove(),
            };
            history.record(&editor.scene);
            return elements;
        }
    };
    if !has_travelled {
        return Vec::new();
    }
    editor.clear_selection();
    editor.scene.visible().to_vec()
}

pub fn run(input: &Input) -> Output {
    package_random::reseed(input.seed);
    let random = Rc::new(Mulberry32::new(input.seed));
    let mut generator = Generator::new(Rc::clone(&random), &input.prefix, input.spread);
    let scene = Scene::new((0..input.shapes).map(|_| generator.element()).collect());
    let mut history = History::new(&scene);
    let mut editor = Editor::new(
        scene,
        Rc::clone(&random),
        generator,
        input.marquee,
        input.moves,
    );
    let mut counts = Vec::new();
    let mut hashes = Vec::new();
    for _ in 0..input.steps {
        let action = next_action(&random, &input.weights);
        let elements = perform(action, &mut editor, &mut history);
        counts.push(elements.len());
        hashes.push(hash::placements(&elements));
    }
    let (elements, visible) = (editor.scene.elements(), editor.scene.visible());
    let bounds = common_bounds(visible);
    Output {
        counts,
        hashes,
        hash: hash::scene(elements),
        visible: visible.len(),
        bounds: vec![bounds.min_x, bounds.min_y, bounds.max_x, bounds.max_y],
        history: history.depth(),
        elements: input
            .detail
            .then(|| elements.iter().map(|element| describe(element)).collect()),
        selection: input.detail.then(|| {
            let selected = editor.selected();
            selected.iter().map(|element| element.id.clone()).collect()
        }),
    }
}
