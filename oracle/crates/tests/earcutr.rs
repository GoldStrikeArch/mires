#[test]
fn triangulate_square_with_hole_and_polygon() {
    // Outer 10x10 square with inner 4x4 hole
    let vertices = vec![
        0.0, 0.0, 10.0, 0.0, 10.0, 10.0, 0.0, 10.0,
        3.0, 3.0, 7.0, 3.0, 7.0, 7.0, 3.0, 7.0,
    ];
    let holes = vec![4usize];
    let triangles = earcutr::earcut(&vertices, &holes, 2).unwrap();
    assert_eq!(triangles.len(), 24); // 8 triangles * 3 indices
    let dev = earcutr::deviation(&vertices, &holes, 2, &triangles);
    assert!(dev < 1e-9);
}
