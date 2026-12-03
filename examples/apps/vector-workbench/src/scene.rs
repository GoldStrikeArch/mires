#![forbid(unsafe_code)]

use std::fmt::Write as _;

use glam::{Mat3, Vec2};
use lyon_tessellation::geom::{Angle, Arc, Vector};
use lyon_tessellation::math::point;
use lyon_tessellation::path::Path;
use lyon_tessellation::{
    BuffersBuilder, FillOptions, FillTessellator, FillVertex, LineCap, LineJoin, StrokeOptions,
    StrokeTessellator, StrokeVertex, VertexBuffers,
};
use mires::prelude::*;
use rstar::{PointDistance, RTree, RTreeObject, AABB};

#[derive(Debug, Clone)]
pub struct SceneShape {
    pub path: Path,
}

#[derive(Debug, Clone)]
pub struct SpatialEntry {
    pub id: u32,
    pub kind: &'static str,
    pub aabb: AABB<[f32; 2]>,
}

impl RTreeObject for SpatialEntry {
    type Envelope = AABB<[f32; 2]>;

    fn envelope(&self) -> Self::Envelope {
        self.aabb
    }
}

impl PointDistance for SpatialEntry {
    fn distance_2(&self, point: &[f32; 2]) -> f32 {
        self.aabb.distance_2(point)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[js_export(rename_all = "camelCase")]
pub struct KnnHit {
    pub shape_id: u32,
    pub kind: String,
    pub dist_millis: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[js_export(rename_all = "camelCase")]
pub struct PackedMeshHeader {
    pub magic: String,
    pub version: u32,
    pub shape_count: u32,
    pub vertex_count: u32,
    pub index_count: u32,
    pub total_bytes: u32,
    pub payload_checksum: String,
}

pub struct BuiltScene {
    pub shapes: Vec<SceneShape>,
    pub rtree: RTree<SpatialEntry>,
    pub trig_checksum: String,
}

/// Quantizes coordinates to exact dyadic 1/256th pixel values so downstream `lyon` sweep-line
/// intersections and `rstar` tree splits receive bit-identical IEEE-754 inputs across all engines.
#[inline]
fn snap_dyadic(v: f32) -> f32 {
    (v * 256.0).round() * (1.0 / 256.0)
}

#[inline]
fn snap_vec(v: Vec2) -> Vec2 {
    Vec2::new(snap_dyadic(v.x), snap_dyadic(v.y))
}

#[inline]
fn to_lyon_pt(v: Vec2) -> lyon_tessellation::math::Point {
    point(v.x, v.y)
}

/// Builds a parametric 2D vector scene exercising `glam` affine transforms and `f32`/`f64`
/// transcendental math (`sin`, `cos`, `atan2`, `hypot`, `mul_add`, `sqrt`, `rem_euclid`).
pub fn build_parametric_scene(shape_count: u32) -> BuiltScene {
    let mut shapes = Vec::with_capacity(shape_count as usize);
    let mut entries = Vec::with_capacity(shape_count as usize);
    let mut trig_accum_f64: f64 = 0.0;
    let mut trig_accum_f32: f32 = 0.0;

    let cols = 20u32;
    let cell_w = 120.0f32;
    let cell_h = 120.0f32;

    for i in 0..shape_count {
        let gx = (i % cols) as f32;
        let gy = (i / cols) as f32;

        // Exercise f64 and f32 transcendental math in mires-std/src/num_float.rs
        let theta_f64 = (f64::from(i) * 0.371_9 + 0.13).rem_euclid(std::f64::consts::TAU);
        let (s64, c64) = theta_f64.sin_cos();
        let radial_f64 = s64.hypot(c64).mul_add(1.5, (s64 * 0.7).atan2(c64 + 2.0));
        trig_accum_f64 = trig_accum_f64.mul_add(0.999_5, radial_f64);

        let theta_f32 = theta_f64 as f32;
        let jitter_x = (theta_f32 * 1.7).cos().mul_add(14.0, 0.0);
        let jitter_y = (theta_f32 * 2.3).sin().mul_add(14.0, 0.0);
        let dist_f32 = jitter_x.hypot(jitter_y);
        trig_accum_f32 += dist_f32 + jitter_y.atan2(jitter_x + 32.0);

        let center = Vec2::new(
            gx.mul_add(cell_w, 60.0 + jitter_x),
            gy.mul_add(cell_h, 60.0 + jitter_y),
        );
        let scale = Vec2::new(
            0.75 + ((i % 5) as f32) * 0.11,
            0.75 + (((i * 3) % 5) as f32) * 0.11,
        );
        let xform = Mat3::from_scale_angle_translation(scale, theta_f32 * 0.5, center);

        let (kind, path, min, max) = match i % 4 {
            0 => build_cubic_petal(xform, 24.0 + (i % 7) as f32 * 2.0),
            1 => build_star_polygon(xform, 5 + (i % 4), 28.0, 12.0),
            2 => build_quadratic_badge(xform, 26.0, 18.0),
            _ => build_arc_crescent(xform, 25.0, 17.0),
        };

        let aabb = AABB::from_corners(min, max);
        entries.push(SpatialEntry { id: i, kind, aabb });
        shapes.push(SceneShape { path });
    }

    // Build R*-tree by incremental insertion to exercise R*-tree splits and reinsertions!
    let mut rtree = RTree::new();
    for entry in entries {
        rtree.insert(entry);
    }

    // Quantize trig diagnostics to 1/100th (far coarser than 1 ULP, detecting real trig errors)
    let trig_q64 = (trig_accum_f64 * 100.0).round() as i64;
    let trig_q32 = (f64::from(trig_accum_f32) * 10.0).round() as i64;
    let trig_checksum = crate::fnv1a_64_hex(format!("{trig_q64}:{trig_q32}").as_bytes());

    BuiltScene {
        shapes,
        rtree,
        trig_checksum,
    }
}

fn update_bounds(min: &mut [f32; 2], max: &mut [f32; 2], p: Vec2) {
    min[0] = min[0].min(p.x);
    min[1] = min[1].min(p.y);
    max[0] = max[0].max(p.x);
    max[1] = max[1].max(p.y);
}

fn build_cubic_petal(xform: Mat3, r: f32) -> (&'static str, Path, [f32; 2], [f32; 2]) {
    let raw_pts = [
        Vec2::new(0.0, -r),
        Vec2::new(r * 1.15, -r * 0.7),
        Vec2::new(r * 0.95, r * 0.8),
        Vec2::new(0.0, r),
        Vec2::new(-r * 0.95, r * 0.8),
        Vec2::new(-r * 1.15, -r * 0.7),
    ];
    let mut pts = [Vec2::ZERO; 6];
    let mut min = [f32::INFINITY; 2];
    let mut max = [f32::NEG_INFINITY; 2];
    for (dst, &src) in pts.iter_mut().zip(raw_pts.iter()) {
        let p = snap_vec(xform.transform_point2(src));
        update_bounds(&mut min, &mut max, p);
        *dst = p;
    }

    let mut b = Path::builder();
    b.begin(to_lyon_pt(pts[0]));
    b.cubic_bezier_to(to_lyon_pt(pts[1]), to_lyon_pt(pts[2]), to_lyon_pt(pts[3]));
    b.cubic_bezier_to(to_lyon_pt(pts[4]), to_lyon_pt(pts[5]), to_lyon_pt(pts[0]));
    b.close();
    ("cubic_petal", b.build(), min, max)
}

fn build_star_polygon(
    xform: Mat3,
    points_n: u32,
    outer_r: f32,
    inner_r: f32,
) -> (&'static str, Path, [f32; 2], [f32; 2]) {
    let total = (points_n * 2) as usize;
    let mut verts = Vec::with_capacity(total);
    let mut min = [f32::INFINITY; 2];
    let mut max = [f32::NEG_INFINITY; 2];

    for k in 0..total {
        let angle = (k as f32) * std::f32::consts::TAU / (total as f32);
        let rad = if k % 2 == 0 { outer_r } else { inner_r };
        let local = Vec2::from_angle(angle) * rad;
        let world = snap_vec(xform.transform_point2(local));
        update_bounds(&mut min, &mut max, world);
        verts.push(world);
    }

    let mut b = Path::builder();
    b.begin(to_lyon_pt(verts[0]));
    for v in &verts[1..] {
        b.line_to(to_lyon_pt(*v));
    }
    b.close();
    ("star_poly", b.build(), min, max)
}

fn build_quadratic_badge(xform: Mat3, w: f32, h: f32) -> (&'static str, Path, [f32; 2], [f32; 2]) {
    let corners = [
        Vec2::new(-w, -h),
        Vec2::new(0.0, -h * 1.35),
        Vec2::new(w, -h),
        Vec2::new(w * 1.25, 0.0),
        Vec2::new(w, h),
        Vec2::new(0.0, h * 1.35),
        Vec2::new(-w, h),
        Vec2::new(-w * 1.25, 0.0),
    ];
    let mut pts = [Vec2::ZERO; 8];
    let mut min = [f32::INFINITY; 2];
    let mut max = [f32::NEG_INFINITY; 2];
    for (dst, &src) in pts.iter_mut().zip(corners.iter()) {
        let p = snap_vec(xform.transform_point2(src));
        update_bounds(&mut min, &mut max, p);
        *dst = p;
    }

    let mut b = Path::builder();
    b.begin(to_lyon_pt(pts[0]));
    b.quadratic_bezier_to(to_lyon_pt(pts[1]), to_lyon_pt(pts[2]));
    b.quadratic_bezier_to(to_lyon_pt(pts[3]), to_lyon_pt(pts[4]));
    b.quadratic_bezier_to(to_lyon_pt(pts[5]), to_lyon_pt(pts[6]));
    b.quadratic_bezier_to(to_lyon_pt(pts[7]), to_lyon_pt(pts[0]));
    b.close();
    ("quad_badge", b.build(), min, max)
}

fn build_arc_crescent(xform: Mat3, rx: f32, ry: f32) -> (&'static str, Path, [f32; 2], [f32; 2]) {
    let arc = Arc {
        center: point(0.0, 0.0),
        radii: Vector::new(rx, ry),
        start_angle: Angle::radians(0.15),
        sweep_angle: Angle::radians(std::f32::consts::TAU * 0.72),
        x_rotation: Angle::radians(0.2),
    };

    let mut min = [f32::INFINITY; 2];
    let mut max = [f32::NEG_INFINITY; 2];
    let mut b = Path::builder();
    let start_w = snap_vec(xform.transform_point2(Vec2::new(arc.from().x, arc.from().y)));
    update_bounds(&mut min, &mut max, start_w);
    b.begin(to_lyon_pt(start_w));

    arc.for_each_quadratic_bezier(&mut |seg| {
        let ctrl = snap_vec(xform.transform_point2(Vec2::new(seg.ctrl.x, seg.ctrl.y)));
        let to = snap_vec(xform.transform_point2(Vec2::new(seg.to.x, seg.to.y)));
        update_bounds(&mut min, &mut max, ctrl);
        update_bounds(&mut min, &mut max, to);
        b.quadratic_bezier_to(to_lyon_pt(ctrl), to_lyon_pt(to));
    });

    let inner = snap_vec(xform.transform_point2(Vec2::new(-rx * 0.2, 0.0)));
    update_bounds(&mut min, &mut max, inner);
    b.line_to(to_lyon_pt(inner));
    b.close();
    ("arc_crescent", b.build(), min, max)
}

pub struct TessellatedScene {
    pub fill_vertices: Vec<f32>,
    pub fill_indices: Vec<u32>,
    pub stroke_vertices: Vec<f32>,
    pub stroke_indices: Vec<u32>,
    pub total_fill_area_centi: i64,
    pub total_stroke_area_centi: i64,
    pub mesh_checksum: String,
}

pub fn tessellate_scene(shapes: &[SceneShape]) -> Result<TessellatedScene, JsError> {
    let mut fill_tess = FillTessellator::new();
    let mut stroke_tess = StrokeTessellator::new();

    let mut fill_geo: VertexBuffers<[f32; 2], u32> = VertexBuffers::new();
    let mut stroke_geo: VertexBuffers<[f32; 2], u32> = VertexBuffers::new();

    let fill_opts = FillOptions::tolerance(0.45);
    let stroke_opts = StrokeOptions::tolerance(0.45)
        .with_line_width(2.25)
        .with_line_join(LineJoin::Round)
        .with_line_cap(LineCap::Round);

    for (idx, shape) in shapes.iter().enumerate() {
        fill_tess
            .tessellate_path(
                &shape.path,
                &fill_opts,
                &mut BuffersBuilder::new(&mut fill_geo, |v: FillVertex| {
                    let p = v.position();
                    [p.x, p.y]
                }),
            )
            .map_err(|e| JsError::new(format!("fill tessellation failed on shape {idx}: {e}")))?;

        // Stroke every 3rd shape to get rich combined fill + stroke geometry without bloating FFI.
        if idx % 3 == 0 {
            stroke_tess
                .tessellate_path(
                    &shape.path,
                    &stroke_opts,
                    &mut BuffersBuilder::new(&mut stroke_geo, |v: StrokeVertex| {
                        let p = v.position();
                        [p.x, p.y]
                    }),
                )
                .map_err(|e| {
                    JsError::new(format!("stroke tessellation failed on shape {idx}: {e}"))
                })?;
        }
    }

    let fill_area = compute_mesh_area(&fill_geo.vertices, &fill_geo.indices);
    let stroke_area = compute_mesh_area(&stroke_geo.vertices, &stroke_geo.indices);

    let mut fill_vertices = Vec::with_capacity(fill_geo.vertices.len() * 2);
    for &[x, y] in &fill_geo.vertices {
        fill_vertices.push(x);
        fill_vertices.push(y);
    }

    let mut stroke_vertices = Vec::with_capacity(stroke_geo.vertices.len() * 2);
    for &[x, y] in &stroke_geo.vertices {
        stroke_vertices.push(x);
        stroke_vertices.push(y);
    }

    // Quantized mesh checksum (stable across libm/V8/JSC)
    let mut digest_buf = String::new();
    let total_fill_area_centi = (fill_area * 100.0).round() as i64;
    let total_stroke_area_centi = (stroke_area * 100.0).round() as i64;
    let _ = writeln!(
        digest_buf,
        "fill:{}:{}:{}|stroke:{}:{}:{}",
        fill_geo.vertices.len(),
        fill_geo.indices.len(),
        total_fill_area_centi,
        stroke_geo.vertices.len(),
        stroke_geo.indices.len(),
        total_stroke_area_centi
    );

    // Sample quantized vertices & indices across both meshes
    for &[x, y] in fill_geo.vertices.iter().step_by(17) {
        let _ = write!(
            digest_buf,
            "{},{};",
            (f64::from(x) * 16.0).round() as i64,
            (f64::from(y) * 16.0).round() as i64
        );
    }
    for &[x, y] in stroke_geo.vertices.iter().step_by(13) {
        let _ = write!(
            digest_buf,
            "{},{};",
            (f64::from(x) * 16.0).round() as i64,
            (f64::from(y) * 16.0).round() as i64
        );
    }

    Ok(TessellatedScene {
        fill_vertices,
        fill_indices: fill_geo.indices,
        stroke_vertices,
        stroke_indices: stroke_geo.indices,
        total_fill_area_centi,
        total_stroke_area_centi,
        mesh_checksum: crate::fnv1a_64_hex(digest_buf.as_bytes()),
    })
}

fn compute_mesh_area(verts: &[[f32; 2]], indices: &[u32]) -> f64 {
    let mut area = 0.0f64;
    for tri in indices.chunks_exact(3) {
        let a = Vec2::from(verts[tri[0] as usize]);
        let b = Vec2::from(verts[tri[1] as usize]);
        let c = Vec2::from(verts[tri[2] as usize]);
        area += f64::from((b - a).perp_dot(c - a).abs()) * 0.5;
    }
    area
}

pub fn query_aabb_hits(rtree: &RTree<SpatialEntry>, min: [f32; 2], max: [f32; 2]) -> Vec<u32> {
    let env = AABB::from_corners(min, max);
    let mut ids: Vec<u32> = rtree
        .locate_in_envelope_intersecting(env)
        .map(|entry| entry.id)
        .collect();
    ids.sort_unstable();
    ids
}

pub fn query_knn(rtree: &RTree<SpatialEntry>, pt: [f32; 2], k: usize) -> Vec<KnnHit> {
    let mut raw: Vec<(u32, u32, &'static str)> = rtree
        .nearest_neighbor_iter_with_distance_2(pt)
        .take(k.saturating_add(4))
        .map(|(entry, d2)| {
            let dist_millis = (f64::from(d2.max(0.0).sqrt()) * 100.0).round() as u32;
            (dist_millis, entry.id, entry.kind)
        })
        .collect();
    raw.sort_by_key(|&(d, id, _)| (d, id));
    raw.truncate(k);
    raw.into_iter()
        .map(|(dist_millis, shape_id, kind)| KnnHit {
            shape_id,
            kind: kind.to_owned(),
            dist_millis,
        })
        .collect()
}

pub fn pack_mesh_binary(shape_count: u32, tess: &TessellatedScene) -> Vec<u8> {
    // Take bounded slice for binary FFI payload: header (24 bytes) + quantized i32 vertex pairs + u32 indices
    let max_verts = (tess.fill_vertices.len() / 2).min(512);
    let max_indices = tess.fill_indices.len().min(1024);

    let mut payload = Vec::with_capacity(max_verts * 8 + max_indices * 4);
    for i in 0..max_verts {
        let qx = (f64::from(tess.fill_vertices[i * 2]) * 16.0).round() as i32;
        let qy = (f64::from(tess.fill_vertices[i * 2 + 1]) * 16.0).round() as i32;
        payload.extend_from_slice(&qx.to_le_bytes());
        payload.extend_from_slice(&qy.to_le_bytes());
    }
    for &idx in &tess.fill_indices[..max_indices] {
        payload.extend_from_slice(&idx.to_le_bytes());
    }

    let payload_hash = crate::fnv1a_64(&payload);

    let mut out = Vec::with_capacity(28 + payload.len());
    out.extend_from_slice(b"VW2D");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&shape_count.to_le_bytes());
    out.extend_from_slice(&(max_verts as u32).to_le_bytes());
    out.extend_from_slice(&(max_indices as u32).to_le_bytes());
    out.extend_from_slice(&payload_hash.to_le_bytes());
    out.extend_from_slice(&payload);
    out
}

pub fn parse_packed_mesh_binary(bytes: &[u8]) -> Result<PackedMeshHeader, JsError> {
    if bytes.len() < 28 {
        return Err(JsError::new(
            "packed mesh buffer shorter than 28-byte header",
        ));
    }
    let magic_bytes = &bytes[0..4];
    if magic_bytes != b"VW2D" {
        return Err(JsError::new("invalid packed mesh magic header"));
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    let shape_count = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    let vertex_count = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    let index_count = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let expected_hash = u64::from_le_bytes([
        bytes[20], bytes[21], bytes[22], bytes[23], bytes[24], bytes[25], bytes[26], bytes[27],
    ]);

    let payload = &bytes[28..];
    let expected_len = (vertex_count as usize) * 8 + (index_count as usize) * 4;
    if payload.len() != expected_len {
        return Err(JsError::new(format!(
            "packed mesh payload size mismatch: got {}, expected {expected_len}",
            payload.len()
        )));
    }
    let actual_hash = crate::fnv1a_64(payload);
    if actual_hash != expected_hash {
        return Err(JsError::new("packed mesh payload checksum mismatch"));
    }

    Ok(PackedMeshHeader {
        magic: String::from("VW2D"),
        version,
        shape_count,
        vertex_count,
        index_count,
        total_bytes: bytes.len() as u32,
        payload_checksum: format!("{actual_hash:016x}"),
    })
}
