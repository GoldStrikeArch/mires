use glam::{Affine3A, DVec3, Mat3, Mat4, Quat, Vec2, Vec3, Vec4};

#[test]
fn vectors_matrices_and_quaternions() {
    let a = Vec3::new(1.0, 2.0, 3.0);
    let b = Vec3::new(4.0, -5.0, 6.0);
    assert!((a.dot(b) - 12.0).abs() < 1e-6);
    assert_eq!(a.cross(b), Vec3::new(27.0, 6.0, -13.0));
    assert!((a.normalize().length() - 1.0).abs() < 1e-6);

    let rot = Quat::from_axis_angle(Vec3::Z, core::f32::consts::FRAC_PI_2);
    let rotated = rot * Vec3::X;
    assert!((rotated - Vec3::Y).length() < 1e-5);

    let half = Quat::IDENTITY.slerp(rot, 0.5);
    let v45 = half * Vec3::X;
    let s = core::f32::consts::FRAC_1_SQRT_2;
    assert!((v45 - Vec3::new(s, s, 0.0)).length() < 1e-5);

    let m = Mat4::from_scale_rotation_translation(
        Vec3::new(2.0, 3.0, 4.0),
        rot,
        Vec3::new(10.0, 20.0, 30.0),
    );
    assert!((m.determinant() - 24.0).abs() < 1e-4);
    let inv = m.inverse();
    let p = Vec3::new(1.5, -2.5, 3.25);
    let roundtrip = inv.transform_point3(m.transform_point3(p));
    assert!((roundtrip - p).length() < 1e-4);

    let aff = Affine3A::from_mat4(m);
    assert!((aff.transform_point3(p) - m.transform_point3(p)).length() < 1e-4);

    let m3 = Mat3::from_cols(
        Vec3::new(3.0, 0.0, 2.0),
        Vec3::new(2.0, 0.0, -2.0),
        Vec3::new(0.0, 1.0, 1.0),
    );
    assert!((m3.determinant() - 10.0).abs() < 1e-5);
    let id = m3 * m3.inverse();
    assert!((id.col(0) - Vec3::X).length() < 1e-5);
    assert!((id.col(1) - Vec3::Y).length() < 1e-5);
    assert!((id.col(2) - Vec3::Z).length() < 1e-5);
}

#[test]
fn double_precision_and_serde() {
    let d1 = DVec3::new(1.25, -2.5, 3.75);
    let d2 = DVec3::new(-0.5, 4.0, 2.0);
    assert!((d1.dot(d2) - (-0.625 - 10.0 + 7.5)).abs() < 1e-12);

    let v2 = Vec2::new(3.0, 4.0);
    assert!((v2.length() - 5.0).abs() < 1e-6);

    let v4 = Vec4::new(1.0, 2.0, 3.0, 4.0);
    let encoded = serde_json::to_string(&v4).unwrap();
    let decoded: Vec4 = serde_json::from_str(&encoded).unwrap();
    assert_eq!(decoded, v4);
}
