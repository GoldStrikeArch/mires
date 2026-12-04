use taffy::geometry::Point;
use taffy::prelude::*;

#[test]
fn flexbox_row_grow_gap_and_padding() {
    let mut tree: TaffyTree<()> = TaffyTree::new();

    let child_a = tree
        .new_leaf(Style {
            size: Size {
                width: length(100.0),
                height: length(50.0),
            },
            ..Default::default()
        })
        .unwrap();

    let child_b = tree
        .new_leaf(Style {
            flex_grow: 1.0,
            size: Size {
                width: auto(),
                height: length(40.0),
            },
            ..Default::default()
        })
        .unwrap();

    let root = tree
        .new_with_children(
            Style {
                display: Display::Flex,
                flex_direction: FlexDirection::Row,
                align_items: AlignItems::CENTER,
                gap: Size {
                    width: length(20.0),
                    height: length(0.0),
                },
                padding: Rect::length(10.0),
                size: Size {
                    width: length(400.0),
                    height: length(100.0),
                },
                ..Default::default()
            },
            &[child_a, child_b],
        )
        .unwrap();

    tree.compute_layout(root, Size::MAX_CONTENT).unwrap();

    let la = tree.layout(child_a).unwrap();
    let lb = tree.layout(child_b).unwrap();
    assert_eq!(la.location, Point { x: 10.0, y: 25.0 });
    assert_eq!(
        la.size,
        Size {
            width: 100.0,
            height: 50.0
        }
    );
    // Available width = 400 - 20 (padding) - 100 (child_a) - 20 (gap) = 260
    assert_eq!(lb.location, Point { x: 130.0, y: 30.0 });
    assert_eq!(
        lb.size,
        Size {
            width: 260.0,
            height: 40.0
        }
    );
}

#[test]
fn css_grid_layout_tracks_and_placement() {
    let mut tree: TaffyTree<()> = TaffyTree::new();

    let cells: Vec<NodeId> = (0..4)
        .map(|_| tree.new_leaf(Style::default()).unwrap())
        .collect();

    let grid = tree
        .new_with_children(
            Style {
                display: Display::Grid,
                grid_template_columns: vec![fr(1.0), fr(2.0)],
                grid_template_rows: vec![length(30.0), length(70.0)],
                gap: Size::length(10.0),
                size: Size {
                    width: length(310.0),
                    height: length(110.0),
                },
                ..Default::default()
            },
            &cells,
        )
        .unwrap();

    tree.compute_layout(grid, Size::MAX_CONTENT).unwrap();

    // Available width = 310 - 10 = 300 -> col0 = 100, col1 = 200.
    let l0 = tree.layout(cells[0]).unwrap();
    let l1 = tree.layout(cells[1]).unwrap();
    let l2 = tree.layout(cells[2]).unwrap();
    let l3 = tree.layout(cells[3]).unwrap();

    assert_eq!(
        l0.size,
        Size {
            width: 100.0,
            height: 30.0
        }
    );
    assert_eq!(l1.location, Point { x: 110.0, y: 0.0 });
    assert_eq!(
        l1.size,
        Size {
            width: 200.0,
            height: 30.0
        }
    );
    assert_eq!(l2.location, Point { x: 0.0, y: 40.0 });
    assert_eq!(
        l2.size,
        Size {
            width: 100.0,
            height: 70.0
        }
    );
    assert_eq!(l3.location, Point { x: 110.0, y: 40.0 });
    assert_eq!(
        l3.size,
        Size {
            width: 200.0,
            height: 70.0
        }
    );
}
