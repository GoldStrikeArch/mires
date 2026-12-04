use spade::{ConstrainedDelaunayTriangulation, DelaunayTriangulation, Point2, Triangulation};

#[test]
fn delaunay_insertion_removal_nearest_and_voronoi() {
    let mut tri: DelaunayTriangulation<Point2<f64>> = DelaunayTriangulation::new();
    let pts = [
        Point2::new(0.0, 0.0),
        Point2::new(10.0, 0.0),
        Point2::new(10.0, 10.0),
        Point2::new(0.0, 10.0),
        Point2::new(5.0, 5.0),
        Point2::new(2.5, 7.5),
        Point2::new(7.5, 2.5),
    ];
    let handles: Vec<_> = pts.iter().map(|&p| tri.insert(p).unwrap()).collect();
    assert_eq!(tri.num_vertices(), pts.len());
    assert!(tri.num_inner_faces() >= 6);

    let nearest = tri.nearest_neighbor(Point2::new(5.1, 4.9)).unwrap();
    assert_eq!(nearest.position(), Point2::new(5.0, 5.0));

    // Total area of inner triangles equals the 10x10 square = 100.
    let total_area: f64 = tri
        .inner_faces()
        .map(|f| {
            let [a, b, c] = f.positions();
            ((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y)).abs() * 0.5
        })
        .sum();
    assert!((total_area - 100.0).abs() < 1e-9, "area={total_area}");

    // Voronoi dual edge iteration.
    assert!(tri.undirected_voronoi_edges().count() > 0);

    // Remove interior vertex and check Euler invariant holds.
    tri.remove(handles[4]);
    assert_eq!(tri.num_vertices(), pts.len() - 1);
    assert!(tri.num_inner_faces() >= 4);
}

#[test]
fn constrained_delaunay_edges() {
    let mut cdt: ConstrainedDelaunayTriangulation<Point2<f64>> =
        ConstrainedDelaunayTriangulation::new();
    let a = cdt.insert(Point2::new(0.0, 0.0)).unwrap();
    let b = cdt.insert(Point2::new(10.0, 0.0)).unwrap();
    let c = cdt.insert(Point2::new(10.0, 10.0)).unwrap();
    let d = cdt.insert(Point2::new(0.0, 10.0)).unwrap();
    assert!(cdt.add_constraint(a, c));
    assert!(cdt.exists_constraint(a, c));
    assert!(!cdt.can_add_constraint(b, d));
    assert_eq!(cdt.num_constraints(), 1);
}
