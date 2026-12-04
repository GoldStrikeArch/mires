use euclid::{
    point2, rect, size2, vec2, Angle, Box2D, Point2D, Rotation2D, Transform2D, Transform3D,
};

struct World;
struct Screen;

#[test]
fn typed_geometry_transforms_and_boxes() {
    let p: Point2D<f64, World> = point2(3.0, 4.0);
    let r: euclid::Rect<f64, World> = rect(0.0_f64, 0.0, 10.0, 20.0);
    assert!(r.contains(p));

    let b1: Box2D<f64, World> = Box2D::new(point2(0.0, 0.0), point2(10.0, 10.0));
    let b2: Box2D<f64, World> = Box2D::new(point2(5.0, 5.0), point2(15.0, 12.0));
    let inter = b1.intersection(&b2).unwrap();
    assert_eq!(inter.size(), size2(5.0, 5.0));
    let union = b1.union(&b2);
    assert_eq!(union.size(), size2(15.0, 12.0));

    let world_to_screen: Transform2D<f64, World, Screen> = Transform2D::scale(2.0, 2.0)
        .then_rotate(Angle::degrees(90.0))
        .then_translate(vec2(100.0, 50.0));
    let mapped = world_to_screen.transform_point(p);
    assert!((mapped.x - 92.0).abs() < 1e-9);
    assert!((mapped.y - 56.0).abs() < 1e-9);

    let inv = world_to_screen.inverse().unwrap();
    let back = inv.transform_point(mapped);
    assert!((back.x - p.x).abs() < 1e-9);
    assert!((back.y - p.y).abs() < 1e-9);

    let rot = Rotation2D::<f64, World, World>::radians(core::f64::consts::FRAC_PI_2);
    let rp = rot.transform_point(point2(1.0, 0.0));
    assert!((rp.x).abs() < 1e-12 && (rp.y - 1.0).abs() < 1e-12);

    let t3 =
        Transform3D::<f64, World, Screen>::translation(1.0, 2.0, 3.0).then_scale(2.0, 3.0, 4.0);
    let inv3 = t3.inverse().unwrap();
    let pt3 = euclid::point3(4.0, -1.0, 2.5);
    let back3 = inv3
        .transform_point3d(t3.transform_point3d(pt3).unwrap())
        .unwrap();
    assert!((back3.x - pt3.x).abs() < 1e-9);
    assert!((back3.y - pt3.y).abs() < 1e-9);
    assert!((back3.z - pt3.z).abs() < 1e-9);
}
