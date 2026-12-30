use mires::ToJs;

use crate::element::Element;

/// The fields are in the order that the reference has them in.
#[derive(ToJs)]
pub struct Output {
    pub counts: Vec<usize>,
    pub hashes: Vec<i32>,
    pub hash: i32,
    pub visible: usize,
    pub bounds: Vec<f64>,
    pub history: (usize, usize),
    #[js(skip_serializing_if_none)]
    pub elements: Option<Vec<ElementOutput>>,
    #[js(skip_serializing_if_none)]
    pub selection: Option<Vec<String>>,
}

#[derive(ToJs)]
#[js(rename_all = "camelCase")]
pub struct ElementOutput {
    id: String,
    #[js(rename = "type")]
    kind: &'static str,
    x: f64,
    y: f64,
    width: f64,
    height: f64,
    angle: f64,
    stroke_color: String,
    background_color: String,
    fill_style: &'static str,
    stroke_width: u32,
    stroke_style: &'static str,
    roughness: u32,
    opacity: u32,
    group_ids: Vec<String>,
    index: Option<String>,
    seed: i32,
    version: u32,
    version_nonce: i32,
    roundness: u32,
    is_deleted: bool,
    points: Vec<(f64, f64)>,
}

pub fn describe(element: &Element) -> ElementOutput {
    ElementOutput {
        id: element.id.clone(),
        kind: element.kind.name(),
        x: element.x.get(),
        y: element.y.get(),
        width: element.width.get(),
        height: element.height.get(),
        angle: element.angle.get(),
        stroke_color: element.stroke_color.clone(),
        background_color: element.background_color.clone(),
        fill_style: element.fill_style,
        stroke_width: element.stroke_width,
        stroke_style: element.stroke_style.name(),
        roughness: element.roughness,
        opacity: element.opacity,
        group_ids: element.group_ids.to_vec(),
        index: element.index().as_deref().map(str::to_owned),
        seed: element.seed,
        version: element.version.get(),
        version_nonce: element.version_nonce.get(),
        roundness: element.roundness.map_or(0, |roundness| roundness.code()),
        is_deleted: element.is_deleted,
        points: element.points().iter().map(|p| (p.x, p.y)).collect(),
    }
}
