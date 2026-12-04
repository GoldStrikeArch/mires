use lyon_geom::{point, CubicBezierSegment, QuadraticBezierSegment};
use lyon_tessellation::path::Path;
use lyon_tessellation::{
    BuffersBuilder, FillOptions, FillRule, FillTessellator, FillVertex, LineCap, LineJoin,
    StrokeOptions, StrokeTessellator, StrokeVertex, VertexBuffers,
};

#[test]
fn lyon_geom_cubic_bezier_operations() {
    let cubic = CubicBezierSegment {
        from: point(0.0_f64, 0.0),
        ctrl1: point(0.0, 10.0),
        ctrl2: point(10.0, 10.0),
        to: point(10.0, 0.0),
    };
    let mid = cubic.sample(0.5);
    assert!((mid.x - 5.0).abs() < 1e-12);
    assert!((mid.y - 7.5).abs() < 1e-12);
    let (left, right) = cubic.split(0.5);
    assert!((left.to.x - right.from.x).abs() < 1e-12);
    assert!(
        (left.approximate_length(1e-4) + right.approximate_length(1e-4)
            - cubic.approximate_length(1e-4))
        .abs()
            < 1e-3
    );
}

#[test]
#[ignore = "Compiler bug (MIRES-ECO-011): lyon_geom QuadraticBezierSegment::bounding_box returns wrong max.y in release-size/release-speed (passes in dev)"]
fn lyon_geom_quad_bounding_box() {
    let quad = QuadraticBezierSegment {
        from: point(0.0_f64, 0.0),
        ctrl: point(5.0, 10.0),
        to: point(10.0, 0.0),
    };
    let bbox = quad.bounding_box();
    assert!((bbox.max.y - 5.0).abs() < 1e-9);
}

#[test]
fn lyon_fill_and_stroke_tessellation() {
    // Square with a square hole (even-odd area = 100 - 16 = 84).
    let mut builder = Path::builder();
    builder.begin(point(0.0_f32, 0.0));
    builder.line_to(point(10.0, 0.0));
    builder.line_to(point(10.0, 10.0));
    builder.line_to(point(0.0, 10.0));
    builder.close();

    builder.begin(point(3.0, 3.0));
    builder.line_to(point(3.0, 7.0));
    builder.line_to(point(7.0, 7.0));
    builder.line_to(point(7.0, 3.0));
    builder.close();
    let path = builder.build();

    let mut mesh: VertexBuffers<[f32; 2], u16> = VertexBuffers::new();
    let mut fill = FillTessellator::new();
    fill.tessellate_path(
        &path,
        &FillOptions::default().with_fill_rule(FillRule::EvenOdd),
        &mut BuffersBuilder::new(&mut mesh, |v: FillVertex| v.position().to_array()),
    )
    .expect("fill tessellation");

    assert!(mesh.indices.len() >= 24 && mesh.indices.len() % 3 == 0);
    let mut area = 0.0_f32;
    for tri in mesh.indices.chunks_exact(3) {
        let a = mesh.vertices[tri[0] as usize];
        let b = mesh.vertices[tri[1] as usize];
        let c = mesh.vertices[tri[2] as usize];
        area += ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])).abs() * 0.5;
    }
    assert!((area - 84.0).abs() < 1e-3, "filled area={area}");

    let mut stroke_mesh: VertexBuffers<[f32; 2], u16> = VertexBuffers::new();
    let mut stroke = StrokeTessellator::new();
    stroke
        .tessellate_path(
            &path,
            &StrokeOptions::default()
                .with_line_width(1.5)
                .with_line_join(LineJoin::Round)
                .with_line_cap(LineCap::Square),
            &mut BuffersBuilder::new(&mut stroke_mesh, |v: StrokeVertex| v.position().to_array()),
        )
        .expect("stroke tessellation");
    assert!(!stroke_mesh.vertices.is_empty());
    assert_eq!(stroke_mesh.indices.len() % 3, 0);
}
