#![forbid(unsafe_code)]

use std::fmt::Write as _;

use mires::prelude::*;
use taffy::prelude::*;

#[derive(Debug, Clone, PartialEq, Eq)]
#[js_export(rename_all = "camelCase")]
pub struct LayoutBox {
    pub id: String,
    pub x_tenths: i32,
    pub y_tenths: i32,
    pub width_tenths: i32,
    pub height_tenths: i32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[js_export(rename_all = "camelCase")]
pub struct LayoutSnapshot {
    pub breakpoint: String,
    pub viewport_width: u32,
    pub viewport_height: u32,
    pub boxes: Vec<LayoutBox>,
    pub checksum: String,
}

pub fn compute_studio_layout(
    headings: &[String],
    line_count: u32,
    html_bytes: u32,
    viewport_width: f32,
    viewport_height: f32,
) -> Result<LayoutSnapshot, JsError> {
    if !(viewport_width.is_finite()
        && viewport_height.is_finite()
        && viewport_width >= 200.0
        && viewport_height >= 200.0)
    {
        return Err(JsError::new("viewport must be finite and >= 200x200"));
    }

    let breakpoint = if viewport_width >= 1100.0 {
        "desktop"
    } else if viewport_width >= 700.0 {
        "tablet"
    } else {
        "mobile"
    };

    let mut tree: TaffyTree<()> = TaffyTree::new();
    let mut tracked: Vec<(String, NodeId)> = Vec::new();

    // 1. Top toolbar (Flexbox row with title, revision badge, mode pills)
    let title_slot = tree
        .new_leaf(Style {
            flex_grow: 1.0,
            min_size: Size {
                width: length(120.0),
                height: length(28.0),
            },
            size: Size {
                width: auto(),
                height: length(32.0),
            },
            ..Default::default()
        })
        .map_err(taffy_err)?;
    let rev_badge = tree
        .new_leaf(Style {
            size: Size {
                width: length(84.0),
                height: length(28.0),
            },
            flex_shrink: 0.0,
            ..Default::default()
        })
        .map_err(taffy_err)?;
    let export_btn = tree
        .new_leaf(Style {
            size: Size {
                width: length(96.0),
                height: length(28.0),
            },
            flex_shrink: 0.0,
            ..Default::default()
        })
        .map_err(taffy_err)?;

    let toolbar = tree
        .new_with_children(
            Style {
                display: Display::Flex,
                flex_direction: FlexDirection::Row,
                align_items: AlignItems::CENTER,
                justify_content: JustifyContent::SPACE_BETWEEN,
                gap: Size {
                    width: length(12.0),
                    height: length(0.0),
                },
                padding: Rect {
                    left: length(16.0),
                    right: length(16.0),
                    top: length(8.0),
                    bottom: length(8.0),
                },
                grid_row: line(1),
                grid_column: if breakpoint == "desktop" {
                    span(3)
                } else if breakpoint == "tablet" {
                    span(2)
                } else {
                    line(1)
                },
                ..Default::default()
            },
            &[title_slot, rev_badge, export_btn],
        )
        .map_err(taffy_err)?;

    // 2. Outline sidebar (Flexbox column with dynamic heading cards)
    let mut outline_children = Vec::with_capacity(headings.len().min(16));
    for (idx, heading) in headings.iter().take(16).enumerate() {
        let h_px = if heading.len() > 24 { 40.0 } else { 26.0 };
        let node = tree
            .new_leaf(Style {
                size: Size {
                    width: percent(1.0),
                    height: length(h_px),
                },
                min_size: Size {
                    width: length(60.0),
                    height: length(24.0),
                },
                max_size: Size {
                    width: auto(),
                    height: length(48.0),
                },
                ..Default::default()
            })
            .map_err(taffy_err)?;
        tracked.push((format!("outline_item_{idx}"), node));
        outline_children.push(node);
    }

    let sidebar = tree
        .new_with_children(
            Style {
                display: if breakpoint == "mobile" {
                    Display::None
                } else {
                    Display::Flex
                },
                flex_direction: FlexDirection::Column,
                gap: Size {
                    width: length(0.0),
                    height: length(6.0),
                },
                padding: Rect {
                    left: length(12.0),
                    right: length(12.0),
                    top: length(12.0),
                    bottom: length(12.0),
                },
                grid_row: line(2),
                grid_column: line(1),
                ..Default::default()
            },
            &outline_children,
        )
        .map_err(taffy_err)?;

    // 3. Editor pane (gutter + code surface inside nested Flexbox)
    let editor_content_h = ((line_count as f32) * 18.0).clamp(160.0, 2400.0);
    let gutter = tree
        .new_leaf(Style {
            size: Size {
                width: length(48.0),
                height: percent(1.0),
            },
            flex_shrink: 0.0,
            ..Default::default()
        })
        .map_err(taffy_err)?;
    let editor_surface = tree
        .new_leaf(Style {
            flex_grow: 1.0,
            min_size: Size {
                width: length(140.0),
                height: length(editor_content_h.min(360.0)),
            },
            size: Size {
                width: auto(),
                height: percent(1.0),
            },
            ..Default::default()
        })
        .map_err(taffy_err)?;

    let editor_pane = tree
        .new_with_children(
            Style {
                display: Display::Flex,
                flex_direction: FlexDirection::Row,
                gap: Size {
                    width: length(8.0),
                    height: length(0.0),
                },
                padding: Rect {
                    left: length(10.0),
                    right: length(10.0),
                    top: length(10.0),
                    bottom: length(10.0),
                },
                grid_row: line(2),
                grid_column: if breakpoint == "desktop" || breakpoint == "tablet" {
                    line(2)
                } else {
                    line(1)
                },
                ..Default::default()
            },
            &[gutter, editor_surface],
        )
        .map_err(taffy_err)?;

    // 4. Preview pane (Flexbox column with rendered section cards)
    let section_count = headings.len().clamp(1, 8);
    let per_section_h = ((html_bytes as f32) / (section_count as f32 * 24.0)).clamp(36.0, 140.0);
    let mut preview_cards = Vec::with_capacity(section_count);
    for idx in 0..section_count {
        let card = tree
            .new_leaf(Style {
                size: Size {
                    width: percent(1.0),
                    height: length(per_section_h),
                },
                min_size: Size {
                    width: length(120.0),
                    height: length(32.0),
                },
                ..Default::default()
            })
            .map_err(taffy_err)?;
        tracked.push((format!("preview_card_{idx}"), card));
        preview_cards.push(card);
    }

    let preview_pane = tree
        .new_with_children(
            Style {
                display: Display::Flex,
                flex_direction: FlexDirection::Column,
                gap: Size {
                    width: length(0.0),
                    height: length(10.0),
                },
                padding: Rect {
                    left: length(16.0),
                    right: length(16.0),
                    top: length(12.0),
                    bottom: length(12.0),
                },
                grid_row: if breakpoint == "desktop" {
                    line(2)
                } else {
                    line(3)
                },
                grid_column: if breakpoint == "desktop" {
                    line(3)
                } else if breakpoint == "tablet" {
                    span(2)
                } else {
                    line(1)
                },
                ..Default::default()
            },
            &preview_cards,
        )
        .map_err(taffy_err)?;

    // 5. Status bar
    let status_bar = tree
        .new_leaf(Style {
            grid_row: if breakpoint == "desktop" {
                line(3)
            } else {
                line(4)
            },
            grid_column: if breakpoint == "desktop" {
                span(3)
            } else if breakpoint == "tablet" {
                span(2)
            } else {
                line(1)
            },
            ..Default::default()
        })
        .map_err(taffy_err)?;

    // 6. Responsive CSS Grid root shell
    let (cols, rows, children): (_, _, Vec<NodeId>) = match breakpoint {
        "desktop" => (
            vec![length(240.0), fr(1.0), fr(1.0)],
            vec![length(48.0), fr(1.0), length(28.0)],
            vec![toolbar, sidebar, editor_pane, preview_pane, status_bar],
        ),
        "tablet" => (
            vec![length(200.0), fr(1.0)],
            vec![length(48.0), fr(1.0), fr(1.0), length(28.0)],
            vec![toolbar, sidebar, editor_pane, preview_pane, status_bar],
        ),
        _ => (
            vec![fr(1.0)],
            vec![length(48.0), fr(1.0), fr(1.0), length(28.0)],
            vec![toolbar, editor_pane, preview_pane, status_bar],
        ),
    };

    let root = tree
        .new_with_children(
            Style {
                display: Display::Grid,
                size: Size {
                    width: length(viewport_width),
                    height: length(viewport_height),
                },
                grid_template_columns: cols,
                grid_template_rows: rows,
                gap: Size {
                    width: length(4.0),
                    height: length(4.0),
                },
                ..Default::default()
            },
            &children,
        )
        .map_err(taffy_err)?;

    tree.compute_layout(
        root,
        Size {
            width: AvailableSpace::Definite(viewport_width),
            height: AvailableSpace::Definite(viewport_height),
        },
    )
    .map_err(taffy_err)?;

    let mut ordered_nodes: Vec<(String, NodeId)> = vec![
        (String::from("root"), root),
        (String::from("toolbar"), toolbar),
        (String::from("title_slot"), title_slot),
        (String::from("rev_badge"), rev_badge),
        (String::from("export_btn"), export_btn),
        (String::from("sidebar"), sidebar),
        (String::from("editor_pane"), editor_pane),
        (String::from("gutter"), gutter),
        (String::from("editor_surface"), editor_surface),
        (String::from("preview_pane"), preview_pane),
        (String::from("status_bar"), status_bar),
    ];
    ordered_nodes.extend(tracked);

    let mut boxes = Vec::with_capacity(ordered_nodes.len());
    let mut digest_buf = String::new();
    for (id, node) in ordered_nodes {
        let layout = tree.layout(node).map_err(taffy_err)?;
        let bx = LayoutBox {
            id,
            x_tenths: quantize_tenths(layout.location.x),
            y_tenths: quantize_tenths(layout.location.y),
            width_tenths: quantize_tenths(layout.size.width),
            height_tenths: quantize_tenths(layout.size.height),
        };
        let _ = writeln!(
            digest_buf,
            "{}:{},{},{},{}",
            bx.id, bx.x_tenths, bx.y_tenths, bx.width_tenths, bx.height_tenths
        );
        boxes.push(bx);
    }

    Ok(LayoutSnapshot {
        breakpoint: breakpoint.to_owned(),
        viewport_width: viewport_width as u32,
        viewport_height: viewport_height as u32,
        boxes,
        checksum: crate::fnv1a_64_hex(digest_buf.as_bytes()),
    })
}

fn quantize_tenths(v: f32) -> i32 {
    (f64::from(v) * 10.0).round() as i32
}

fn taffy_err(err: taffy::TaffyError) -> JsError {
    JsError::new(format!("taffy layout error: {err}"))
}
