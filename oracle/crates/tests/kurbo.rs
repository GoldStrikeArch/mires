use kurbo::{
    Affine, BezPath, Circle, CubicBez, Line, ParamCurve, ParamCurveArclen, ParamCurveExtrema,
    ParamCurveNearest, Point, QuadBez, Shape,
};

#[test]
fn bezier_curves_arclen_nearest_and_intersections() {
    let c = CubicBez::new(
        Point::new(0.0, 0.0),
        Point::new(0.0, 10.0),
        Point::new(10.0, 10.0),
        Point::new(10.0, 0.0),
    );
    let mid = c.eval(0.5);
    assert!((mid.x - 5.0).abs() < 1e-12);
    assert!((mid.y - 7.5).abs() < 1e-12);

    let len = c.arclen(1e-6);
    assert!(len > 14.0 && len < 22.0, "len={len}");
    let bbox = ParamCurveExtrema::bounding_box(&c);
    assert!((bbox.min_x() - 0.0).abs() < 1e-9);
    assert!((bbox.max_x() - 10.0).abs() < 1e-9);
    assert!((bbox.max_y() - 7.5).abs() < 1e-9);

    let nearest = c.nearest(Point::new(5.0, 8.0), 1e-6);
    assert!((nearest.t - 0.5).abs() < 1e-4);
    assert!((nearest.distance_sq - 0.25).abs() < 1e-4);

    let q = QuadBez::new(
        Point::new(0.0, 0.0),
        Point::new(5.0, 10.0),
        Point::new(10.0, 0.0),
    );
    let line = Line::new(Point::new(0.0, 2.5), Point::new(10.0, 2.5));
    let seg = kurbo::PathSeg::Quad(q);
    let hits = seg.intersect_line(line);
    assert_eq!(hits.len(), 2);
}

#[test]
fn bezpath_svg_roundtrip_and_area() {
    let circle = Circle::new((5.0, 5.0), 4.0);
    let mut path = circle.to_path(1e-4);
    assert!((path.area().abs() - core::f64::consts::PI * 16.0).abs() < 1e-2);

    path.apply_affine(Affine::translate((10.0, -5.0)));
    let bbox = path.bounding_box();
    assert!((bbox.center().x - 15.0).abs() < 1e-3);
    assert!((bbox.center().y - 0.0).abs() < 1e-3);

    let svg = "M 0 0 L 10 0 L 10 5 C 10 8 7 10 5 10 Z";
    let parsed = BezPath::from_svg(svg).expect("valid SVG path");
    assert!(parsed.area().abs() > 50.0);
    let emitted = parsed.to_svg();
    let reparsed = BezPath::from_svg(&emitted).expect("reparse emitted SVG");
    assert!((reparsed.area() - parsed.area()).abs() < 1e-9);
}
