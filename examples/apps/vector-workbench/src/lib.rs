#![forbid(unsafe_code)]

//! 2D Vector Geometry, Tessellation & Spatial-Index Engine (`vector-workbench`).
//!
//! Combines `glam` (pure scalar mode) + `lyon_tessellation` + `rstar` + `mires` under
//! `#![forbid(unsafe_code)]` to stress `mires-std/src/num_float.rs` transcendental math
//! (`f32`/`f64`), tight geometry tessellation loops, generic R*-tree spatial indexing over
//! 320+ bounding boxes, typed float/index buffers (`Vec<f32>`, `Vec<u32>`), and bulk
//! `JsUint8Array` binary FFI transfer.

mod scene;

use std::fmt::Write as _;

use mires::prelude::*;
use mires::JsUint8Array;

pub use scene::{KnnHit, PackedMeshHeader};

#[derive(Debug, Clone, PartialEq)]
#[js_export(rename_all = "camelCase")]
pub struct VectorSceneReport {
    pub shape_count: u32,
    pub fill_vertex_count: u32,
    pub fill_index_count: u32,
    pub stroke_vertex_count: u32,
    pub stroke_index_count: u32,
    pub total_fill_area_centi: i64,
    pub total_stroke_area_centi: i64,
    pub viewport_hit_total: u32,
    pub knn_query_total: u32,
    pub sample_fill_vertices: Vec<f32>,
    pub sample_fill_indices: Vec<u32>,
    pub sample_stroke_vertices: Vec<f32>,
    pub sample_stroke_indices: Vec<u32>,
    pub trig_checksum: String,
    pub mesh_checksum: String,
    pub spatial_checksum: String,
    pub packed_bytes_checksum: String,
    pub master_digest: String,
}

/// Runs the full 2D vector pipeline over `shape_count` (typically 320+) shapes:
/// parametric transforms -> `lyon_tessellation` fill+stroke -> `rstar` R-tree -> 16 viewport
/// hit-tests + 16 kNN queries -> compact buffers & bit-stable quantized checksums.
#[js_export(rename_all = "camelCase")]
pub fn run_vector_benchmark(shape_count: u32) -> Result<VectorSceneReport, JsError> {
    if shape_count == 0 || shape_count > 1000 {
        return Err(JsError::new("shape_count must be in 1..=1000"));
    }

    let built = scene::build_parametric_scene(shape_count);
    let tess = scene::tessellate_scene(&built.shapes)?;

    // 16 deterministic viewport AABB hit-tests + 16 k-nearest-neighbor queries
    let mut spatial_buf = String::new();
    let mut viewport_hit_total = 0u32;
    let mut knn_query_total = 0u32;

    for q in 0..16u32 {
        let vx = (q % 4) as f32 * 550.0 + 35.0;
        let vy = (q / 4) as f32 * 450.0 + 35.0;
        let hits = scene::query_aabb_hits(&built.rtree, [vx, vy], [vx + 340.0, vy + 280.0]);
        viewport_hit_total += hits.len() as u32;
        let _ = write!(spatial_buf, "vp{q}:");
        for id in &hits {
            let _ = write!(spatial_buf, "{id},");
        }
        spatial_buf.push('\n');

        let px = vx + 173.5;
        let py = vy + 141.5;
        let knn = scene::query_knn(&built.rtree, [px, py], 8);
        knn_query_total += knn.len() as u32;
        let _ = write!(spatial_buf, "knn{q}:");
        for hit in &knn {
            let _ = write!(spatial_buf, "{}@{},", hit.shape_id, hit.dist_millis);
        }
        spatial_buf.push('\n');
    }

    let spatial_checksum = fnv1a_64_hex(spatial_buf.as_bytes());

    let packed = scene::pack_mesh_binary(shape_count, &tess);
    let header = scene::parse_packed_mesh_binary(&packed)?;
    let packed_bytes_checksum = header.payload_checksum;

    let master_payload = format!(
        "{shape_count}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
        tess.fill_vertices.len() / 2,
        tess.fill_indices.len(),
        tess.stroke_vertices.len() / 2,
        tess.stroke_indices.len(),
        viewport_hit_total,
        knn_query_total,
        built.trig_checksum,
        tess.mesh_checksum,
        spatial_checksum,
        packed_bytes_checksum
    );
    let master_digest = fnv1a_64_hex(master_payload.as_bytes());

    // Marshal compact typed float/index slices across `#[js_export]`
    let sample_fill_vertices = tess.fill_vertices.iter().copied().take(512).collect();
    let sample_fill_indices = tess.fill_indices.iter().copied().take(768).collect();
    let sample_stroke_vertices = tess.stroke_vertices.iter().copied().take(512).collect();
    let sample_stroke_indices = tess.stroke_indices.iter().copied().take(768).collect();

    Ok(VectorSceneReport {
        shape_count,
        fill_vertex_count: (tess.fill_vertices.len() / 2) as u32,
        fill_index_count: tess.fill_indices.len() as u32,
        stroke_vertex_count: (tess.stroke_vertices.len() / 2) as u32,
        stroke_index_count: tess.stroke_indices.len() as u32,
        total_fill_area_centi: tess.total_fill_area_centi,
        total_stroke_area_centi: tess.total_stroke_area_centi,
        viewport_hit_total,
        knn_query_total,
        sample_fill_vertices,
        sample_fill_indices,
        sample_stroke_vertices,
        sample_stroke_indices,
        trig_checksum: built.trig_checksum,
        mesh_checksum: tess.mesh_checksum,
        spatial_checksum,
        packed_bytes_checksum,
        master_digest,
    })
}

/// Interactive viewport AABB intersection hit-test against the `rstar` R-tree.
#[js_export(rename_all = "camelCase")]
pub fn query_viewport_hits(
    shape_count: u32,
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
) -> Result<Vec<u32>, JsError> {
    if shape_count == 0 || shape_count > 1000 {
        return Err(JsError::new("shape_count must be in 1..=1000"));
    }
    let built = scene::build_parametric_scene(shape_count);
    Ok(scene::query_aabb_hits(
        &built.rtree,
        [min_x.min(max_x), min_y.min(max_y)],
        [min_x.max(max_x), min_y.max(max_y)],
    ))
}

/// Interactive k-nearest-neighbor spatial query against the `rstar` R-tree.
#[js_export(rename_all = "camelCase")]
pub fn query_knn_shapes(shape_count: u32, x: f32, y: f32, k: u32) -> Result<Vec<KnnHit>, JsError> {
    if shape_count == 0 || shape_count > 1000 {
        return Err(JsError::new("shape_count must be in 1..=1000"));
    }
    let built = scene::build_parametric_scene(shape_count);
    Ok(scene::query_knn(&built.rtree, [x, y], k as usize))
}

/// Packs the quantized tessellated mesh into a binary byte vector (callable on both native and JS).
#[js_export(rename_all = "camelCase")]
pub fn export_packed_mesh_vec(shape_count: u32) -> Result<Vec<u8>, JsError> {
    if shape_count == 0 || shape_count > 1000 {
        return Err(JsError::new("shape_count must be in 1..=1000"));
    }
    let built = scene::build_parametric_scene(shape_count);
    let tess = scene::tessellate_scene(&built.shapes)?;
    Ok(scene::pack_mesh_binary(shape_count, &tess))
}

/// Verifies a packed binary mesh buffer and returns its parsed header.
#[js_export(rename_all = "camelCase")]
pub fn inspect_packed_mesh_vec(bytes: Vec<u8>) -> Result<PackedMeshHeader, JsError> {
    scene::parse_packed_mesh_binary(&bytes)
}

/// Exports the packed binary mesh directly as a JS `Uint8Array` via `JsUint8Array::from_slice`.
#[js_export(rename_all = "camelCase")]
pub fn export_packed_mesh_uint8(shape_count: u32) -> Result<JsValue, JsError> {
    let bytes = export_packed_mesh_vec(shape_count)?;
    Ok(JsUint8Array::from_slice(&bytes).as_value())
}

/// Accepts a JS `Uint8Array` via `JsUint8Array::try_from`, copies it in bulk, and validates it.
#[js_export(rename_all = "camelCase")]
pub fn inspect_packed_mesh_uint8(buf: JsValue) -> Result<PackedMeshHeader, JsError> {
    let view = JsUint8Array::try_from(buf)
        .map_err(|_| JsError::new("expected a Uint8Array packed mesh buffer"))?;
    let bytes = view.to_vec();
    scene::parse_packed_mesh_binary(&bytes)
}

pub(crate) fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

pub(crate) fn fnv1a_64_hex(bytes: &[u8]) -> String {
    format!("{:016x}", fnv1a_64(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_and_tessellates_320_shapes_with_rtree_queries() {
        let r1 = run_vector_benchmark(320).expect("320-shape benchmark");
        let r2 = run_vector_benchmark(320).expect("320-shape benchmark repeat");
        assert_eq!(r1, r2);
        assert_eq!(r1.shape_count, 320);
        assert!(
            r1.fill_vertex_count > 3000,
            "verts={}",
            r1.fill_vertex_count
        );
        assert!(
            r1.fill_index_count > 6000,
            "indices={}",
            r1.fill_index_count
        );
        assert!(r1.stroke_vertex_count > 1000);
        assert!(r1.total_fill_area_centi > 0);
        assert!(r1.total_stroke_area_centi > 0);
        assert!(r1.viewport_hit_total > 100);
        assert_eq!(r1.knn_query_total, 16 * 8);
        assert_eq!(r1.sample_fill_vertices.len(), 512);
        assert_eq!(r1.sample_fill_indices.len(), 768);
        println!("VECTOR_WORKBENCH_DIGEST={}", r1.master_digest);
    }

    #[test]
    fn packed_binary_mesh_round_trip_and_tamper_detection() {
        let mut bytes = export_packed_mesh_vec(64).expect("pack 64 shapes");
        let hdr = inspect_packed_mesh_vec(bytes.clone()).expect("inspect valid");
        assert_eq!(hdr.magic, "VW2D");
        assert_eq!(hdr.version, 1);
        assert_eq!(hdr.shape_count, 64);
        assert!(hdr.vertex_count > 0);
        assert!(hdr.index_count > 0);

        // Corrupt a payload byte -> checksum mismatch error
        let last = bytes.len() - 1;
        bytes[last] ^= 0xff;
        assert!(inspect_packed_mesh_vec(bytes).is_err());
    }

    #[test]
    fn interactive_viewport_and_knn_queries_work() {
        let hits = query_viewport_hits(320, 0.0, 0.0, 500.0, 500.0).expect("viewport hits");
        assert!(hits.len() >= 10, "expected >=10 hits, got {}", hits.len());
        let knn = query_knn_shapes(320, 250.0, 250.0, 5).expect("knn");
        assert_eq!(knn.len(), 5);
        for w in knn.windows(2) {
            assert!(w[0].dist_millis <= w[1].dist_millis);
        }
    }
}
