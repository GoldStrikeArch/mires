use geo::{
    Area, BooleanOps, Centroid, Contains, ConvexHull, Distance, Haversine, LineString, MultiPoint,
    Point, Polygon, Simplify, TriangulateDelaunayUnconstrained, TriangulateEarcut,
};

#[test]
fn polygon_area_contains_hull_and_triangulation() {
    let sq1: Polygon<f64> = Polygon::new(
        LineString::from(vec![
            (0.0_f64, 0.0),
            (10.0, 0.0),
            (10.0, 10.0),
            (0.0, 10.0),
            (0.0, 0.0),
        ]),
        vec![],
    );

    assert!((sq1.unsigned_area() - 100.0).abs() < 1e-9);
    assert!(sq1.contains(&Point::new(5.0, 5.0)));
    assert!(!sq1.contains(&Point::new(12.0, 5.0)));
    assert_eq!(sq1.centroid(), Some(Point::new(5.0, 5.0)));

    let pts = MultiPoint::from(vec![
        (0.0_f64, 0.0),
        (4.0, 0.0),
        (4.0, 4.0),
        (0.0, 4.0),
        (2.0, 2.0),
        (1.0, 3.0),
    ]);
    let hull = pts.convex_hull();
    assert!((hull.unsigned_area() - 16.0).abs() < 1e-9);

    let ear_tris = sq1.earcut_triangles();
    assert_eq!(ear_tris.len(), 2);
    let ear_area: f64 = ear_tris.iter().map(|t| t.unsigned_area()).sum();
    assert!((ear_area - 100.0).abs() < 1e-9);

    let spade_tris = sq1.unconstrained_triangulation().unwrap();
    let spade_area: f64 = spade_tris.iter().map(|t| t.unsigned_area()).sum();
    assert!((spade_area - 100.0).abs() < 1e-9);
}

#[test]
fn simplify_and_haversine_distance() {
    let line = LineString::from(vec![
        (0.0, 0.0),
        (1.0, 0.05),
        (2.0, 0.0),
        (3.0, 5.0),
        (4.0, 5.02),
        (5.0, 5.0),
    ]);
    let simplified = line.simplify(0.2);
    assert_eq!(simplified.0.len(), 4);

    // New York to London ~5570 km.
    let nyc = Point::new(-74.0060_f64, 40.7128);
    let lon = Point::new(-0.1278_f64, 51.5074);
    let meters = Haversine.distance(nyc, lon);
    assert!(
        meters > 5_550_000.0 && meters < 5_600_000.0,
        "meters={meters}"
    );
}

#[test]
fn polygon_boolean_ops_union_intersection_difference() {
    let sq1: Polygon<f64> = Polygon::new(
        LineString::from(vec![
            (0.0_f64, 0.0),
            (10.0, 0.0),
            (10.0, 10.0),
            (0.0, 10.0),
            (0.0, 0.0),
        ]),
        vec![],
    );
    let sq2: Polygon<f64> = Polygon::new(
        LineString::from(vec![
            (5.0_f64, 0.0),
            (15.0, 0.0),
            (15.0, 10.0),
            (5.0, 10.0),
            (5.0, 0.0),
        ]),
        vec![],
    );

    let union = sq1.union(&sq2);
    let inter = sq1.intersection(&sq2);
    let diff = sq1.difference(&sq2);
    let xor = sq1.xor(&sq2);

    assert!((union.unsigned_area() - 150.0).abs() < 1e-6);
    assert!((inter.unsigned_area() - 50.0).abs() < 1e-6);
    assert!((diff.unsigned_area() - 50.0).abs() < 1e-6);
    assert!((xor.unsigned_area() - 100.0).abs() < 1e-6);
}
