use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use glam::Vec3;
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum MeshExportMode {
    #[default]
    UniformGrid,
    AdaptiveQuadtree,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct MeshExportOptions {
    pub mode: MeshExportMode,
    pub max_grid_res: u32,
    pub error_threshold: f32,
    pub skirt_depth_m: f32,
    pub bake_vertex_colors: bool,
    pub export_lods: bool,
    pub export_collision: bool,
}

impl Default for MeshExportOptions {
    fn default() -> Self {
        Self {
            mode: MeshExportMode::UniformGrid,
            max_grid_res: 256,
            error_threshold: 0.35,
            skirt_depth_m: 8.0,
            bake_vertex_colors: false,
            export_lods: false,
            export_collision: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct MeshBuffers {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub uvs1: Vec<[f32; 2]>,
    pub colors: Option<Vec<[f32; 4]>>,
    pub indices: Vec<u32>,
    pub pos_min: [f32; 3],
    pub pos_max: [f32; 3],
}

pub fn sample_height_bilinear(data: &[f32], width: u32, height: u32, u: f32, v: f32) -> f32 {
    if data.is_empty() || width == 0 || height == 0 {
        return 0.0;
    }
    let fx = u.clamp(0.0, 1.0) * (width - 1) as f32;
    let fy = v.clamp(0.0, 1.0) * (height - 1) as f32;
    let x0 = (fx.floor() as u32).min(width - 1);
    let y0 = (fy.floor() as u32).min(height - 1);
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;

    let h00 = data[(y0 * width + x0) as usize];
    let h10 = data[(y0 * width + x1) as usize];
    let h01 = data[(y1 * width + x0) as usize];
    let h11 = data[(y1 * width + x1) as usize];

    let a = h00 + (h10 - h00) * tx;
    let b = h01 + (h11 - h01) * tx;
    let res = a + (b - a) * ty;
    if res.is_finite() { res } else { 0.0 }
}

fn eval_vertex_attrs(
    heights: &[f32],
    width: u32,
    height: u32,
    u: f32,
    v: f32,
    eps: f32,
    step_world: f32,
    world_size: f32,
    height_scale: f32,
    bake_colors: bool,
) -> ([f32; 3], [f32; 3], [f32; 2], [f32; 2], [f32; 4]) {
    let px = (u - 0.5) * world_size;
    let pz = (v - 0.5) * world_size;
    let h = sample_height_bilinear(heights, width, height, u, v);
    let py = h * height_scale;

    let hl = sample_height_bilinear(heights, width, height, u - eps, v) * height_scale;
    let hr = sample_height_bilinear(heights, width, height, u + eps, v) * height_scale;
    let hd = sample_height_bilinear(heights, width, height, u, v - eps) * height_scale;
    let hu = sample_height_bilinear(heights, width, height, u, v + eps) * height_scale;

    let nrm = Vec3::new(hl - hr, 2.0 * step_world.max(1e-4), hd - hu).normalize_or_zero();
    let slope_01 = (1.0 - nrm.y.clamp(0.0, 1.0)).clamp(0.0, 1.0);
    let avg_nb = (hl + hr + hd + hu) * 0.25;
    let cavity = ((py - avg_nb) / height_scale.max(1.0) * 8.0 + 0.5).clamp(0.0, 1.0);
    let col = if bake_colors {
        [slope_01, h.clamp(0.0, 1.0), cavity, 1.0]
    } else {
        [1.0, 1.0, 1.0, 1.0]
    };
    (
        [px, py, pz],
        [nrm.x, nrm.y, nrm.z],
        [u, v],
        [u * 4.0, v * 4.0],
        col,
    )
}

pub fn build_terrain_mesh(
    heights: &[f32],
    width: u32,
    height: u32,
    mesh_res: u32,
    world_size: f32,
    height_scale: f32,
) -> MeshBuffers {
    let n = mesh_res.max(2);
    let count = (n * n) as usize;
    let mut positions = Vec::with_capacity(count);
    let mut normals = Vec::with_capacity(count);
    let mut uvs = Vec::with_capacity(count);
    let mut uvs1 = Vec::with_capacity(count);
    let mut pos_min = [f32::INFINITY; 3];
    let mut pos_max = [f32::NEG_INFINITY; 3];

    let step_world = world_size / (n - 1) as f32;
    let eps = 1.0 / (n - 1) as f32;

    for z in 0..n {
        let v = z as f32 / (n - 1) as f32;
        for x in 0..n {
            let u = x as f32 / (n - 1) as f32;
            let (p, nrm, uv0, uv1, _) = eval_vertex_attrs(
                heights,
                width,
                height,
                u,
                v,
                eps,
                step_world,
                world_size,
                height_scale,
                false,
            );
            for k in 0..3 {
                pos_min[k] = pos_min[k].min(p[k]);
                pos_max[k] = pos_max[k].max(p[k]);
            }
            positions.push(p);
            normals.push(nrm);
            uvs.push(uv0);
            uvs1.push(uv1);
        }
    }

    let mut indices = Vec::with_capacity(((n - 1) * (n - 1) * 6) as usize);
    for z in 0..(n - 1) {
        for x in 0..(n - 1) {
            let i0 = z * n + x;
            let i1 = i0 + 1;
            let i2 = i0 + n;
            let i3 = i2 + 1;
            indices.push(i0);
            indices.push(i2);
            indices.push(i1);
            indices.push(i1);
            indices.push(i2);
            indices.push(i3);
        }
    }

    MeshBuffers {
        positions,
        normals,
        uvs,
        uvs1,
        colors: None,
        indices,
        pos_min,
        pos_max,
    }
}

#[derive(Clone, Copy, Debug)]
struct QuadCell {
    x0: u32,
    z0: u32,
    size: u32,
}

fn cell_bilinear_error_m(
    heights: &[f32],
    width: u32,
    height: u32,
    grid_n: u32,
    cell: QuadCell,
    height_scale: f32,
) -> f32 {
    let inv = 1.0 / grid_n as f32;
    let u0 = cell.x0 as f32 * inv;
    let u1 = (cell.x0 + cell.size) as f32 * inv;
    let v0 = cell.z0 as f32 * inv;
    let v1 = (cell.z0 + cell.size) as f32 * inv;

    let h00 = sample_height_bilinear(heights, width, height, u0, v0);
    let h10 = sample_height_bilinear(heights, width, height, u1, v0);
    let h01 = sample_height_bilinear(heights, width, height, u0, v1);
    let h11 = sample_height_bilinear(heights, width, height, u1, v1);

    let samples = if cell.size >= 8 { 4 } else { 2 };
    let mut max_err = 0.0f32;
    for sy in 0..=samples {
        let ty = sy as f32 / samples as f32;
        let v = v0 + (v1 - v0) * ty;
        let top = h00 + (h10 - h00) * ty;
        let bot = h01 + (h11 - h01) * ty;
        let _ = (top, bot);
        for sx in 0..=samples {
            let tx = sx as f32 / samples as f32;
            let u = u0 + (u1 - u0) * tx;
            let bilinear = (h00 + (h10 - h00) * tx) * (1.0 - ty) + (h01 + (h11 - h01) * tx) * ty;
            let actual = sample_height_bilinear(heights, width, height, u, v);
            let err = (actual - bilinear).abs() * height_scale;
            if err > max_err {
                max_err = err;
            }
        }
    }
    max_err
}

/// Build an adaptive restricted-quadtree (2:1 balanced, zero T-junction) terrain mesh with
/// optional edge skirts and `COLOR_0` vertex color attributes.
pub fn build_adaptive_terrain_mesh(
    heights: &[f32],
    width: u32,
    height: u32,
    options: &MeshExportOptions,
    world_size: f32,
    height_scale: f32,
) -> MeshBuffers {
    let grid_n = options.max_grid_res.clamp(16, 512).next_power_of_two();
    let min_cell = 2u32; // center-fan uses midpoint (x0 + size/2) cleanly when size >= 2
    let min_split_for_base = (grid_n / 4).max(min_cell);

    let mut leaves: Vec<QuadCell> = Vec::new();
    let mut stack = vec![QuadCell {
        x0: 0,
        z0: 0,
        size: grid_n,
    }];

    while let Some(cell) = stack.pop() {
        let should_split = cell.size > min_cell
            && (cell.size > min_split_for_base
                || cell_bilinear_error_m(heights, width, height, grid_n, cell, height_scale)
                    > options.error_threshold.max(1e-4));
        if should_split {
            let half = cell.size / 2;
            stack.push(QuadCell { x0: cell.x0, z0: cell.z0, size: half });
            stack.push(QuadCell { x0: cell.x0 + half, z0: cell.z0, size: half });
            stack.push(QuadCell { x0: cell.x0, z0: cell.z0 + half, size: half });
            stack.push(QuadCell { x0: cell.x0 + half, z0: cell.z0 + half, size: half });
        } else {
            leaves.push(cell);
        }
    }

    // 2:1 balance pass: any cell touching a neighbor smaller than cell.size / 2 must split.
    // Because min_cell >= 2, no cell can ever force a split below min_cell unless neighbor < 1 (impossible).
    loop {
        let mut cell_map: HashMap<(u32, u32), usize> = HashMap::with_capacity(leaves.len());
        for (idx, c) in leaves.iter().enumerate() {
            cell_map.insert((c.x0, c.z0), idx);
        }
        let mut need_split = vec![false; leaves.len()];
        for (idx, c) in leaves.iter().enumerate() {
            if c.size <= min_cell {
                continue;
            }
            let half = c.size / 2;
            // Check edge midpoints inside each adjacent region to detect finer neighbors (size <= c.size / 4)
            let probes = [
                // North edge (z = z0 - 1)
                (c.z0 > 0).then_some((c.x0 + half / 2, c.z0.saturating_sub(1))),
                (c.z0 > 0).then_some((c.x0 + half + half / 2, c.z0.saturating_sub(1))),
                // South edge (z = z0 + size)
                (c.z0 + c.size < grid_n).then_some((c.x0 + half / 2, c.z0 + c.size)),
                (c.z0 + c.size < grid_n).then_some((c.x0 + half + half / 2, c.z0 + c.size)),
                // West edge (x = x0 - 1)
                (c.x0 > 0).then_some((c.x0.saturating_sub(1), c.z0 + half / 2)),
                (c.x0 > 0).then_some((c.x0.saturating_sub(1), c.z0 + half + half / 2)),
                // East edge (x = x0 + size)
                (c.x0 + c.size < grid_n).then_some((c.x0 + c.size, c.z0 + half / 2)),
                (c.x0 + c.size < grid_n).then_some((c.x0 + c.size, c.z0 + half + half / 2)),
            ];
            for probe in probes.into_iter().flatten() {
                if has_finer_cell_at(&leaves, probe.0, probe.1, half) {
                    need_split[idx] = true;
                    break;
                }
            }
        }
        if !need_split.iter().any(|&b| b) {
            break;
        }
        let mut next = Vec::with_capacity(leaves.len() + 16);
        for (idx, c) in leaves.into_iter().enumerate() {
            if need_split[idx] && c.size > min_cell {
                let half = c.size / 2;
                next.push(QuadCell { x0: c.x0, z0: c.z0, size: half });
                next.push(QuadCell { x0: c.x0 + half, z0: c.z0, size: half });
                next.push(QuadCell { x0: c.x0, z0: c.z0 + half, size: half });
                next.push(QuadCell { x0: c.x0 + half, z0: c.z0 + half, size: half });
            } else {
                next.push(c);
            }
        }
        leaves = next;
    }

    // Lookup table of corner vertices (gx, gz) belonging to leaves so we know if edge midpoints exist
    let mut corner_exists: HashMap<(u32, u32), u32> = HashMap::new();
    for c in &leaves {
        corner_exists.insert((c.x0, c.z0), c.size);
        corner_exists.insert((c.x0 + c.size, c.z0), c.size);
        corner_exists.insert((c.x0, c.z0 + c.size), c.size);
        corner_exists.insert((c.x0 + c.size, c.z0 + c.size), c.size);
    }

    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut uvs1 = Vec::new();
    let mut colors = if options.bake_vertex_colors {
        Some(Vec::new())
    } else {
        None
    };
    let mut pos_min = [f32::INFINITY; 3];
    let mut pos_max = [f32::NEG_INFINITY; 3];
    let mut vert_cache: HashMap<(u32, u32), u32> = HashMap::new();

    let inv = 1.0 / grid_n as f32;
    let eps = inv;
    let step_world = world_size * inv;

    let mut get_or_insert = |gx: u32, gz: u32| -> u32 {
        if let Some(&idx) = vert_cache.get(&(gx, gz)) {
            return idx;
        }
        let u = gx as f32 * inv;
        let v = gz as f32 * inv;
        let (p, nrm, uv0, uv1, col) = eval_vertex_attrs(
            heights,
            width,
            height,
            u,
            v,
            eps,
            step_world,
            world_size,
            height_scale,
            options.bake_vertex_colors,
        );
        for k in 0..3 {
            pos_min[k] = pos_min[k].min(p[k]);
            pos_max[k] = pos_max[k].max(p[k]);
        }
        let idx = positions.len() as u32;
        positions.push(p);
        normals.push(nrm);
        uvs.push(uv0);
        uvs1.push(uv1);
        if let Some(ref mut cols) = colors {
            cols.push(col);
        }
        vert_cache.insert((gx, gz), idx);
        idx
    };

    let mut indices = Vec::with_capacity(leaves.len() * 12);
    for c in &leaves {
        let half = c.size / 2;
        let center_idx = get_or_insert(c.x0 + half, c.z0 + half);

        // Build CCW perimeter (viewed from +Y looking down, +X right, +Z down -> CCW order is
        // TopLeft -> BottomLeft -> BottomRight -> TopRight).
        let mut ring: Vec<u32> = Vec::with_capacity(8);
        let x0 = c.x0;
        let x1 = c.x0 + half;
        let x2 = c.x0 + c.size;
        let z0 = c.z0;
        let z1 = c.z0 + half;
        let z2 = c.z0 + c.size;

        ring.push(get_or_insert(x0, z0));
        if corner_exists.contains_key(&(x0, z1)) {
            ring.push(get_or_insert(x0, z1));
        }
        ring.push(get_or_insert(x0, z2));
        if corner_exists.contains_key(&(x1, z2)) {
            ring.push(get_or_insert(x1, z2));
        }
        ring.push(get_or_insert(x2, z2));
        if corner_exists.contains_key(&(x2, z1)) {
            ring.push(get_or_insert(x2, z1));
        }
        ring.push(get_or_insert(x2, z0));
        if corner_exists.contains_key(&(x1, z0)) {
            ring.push(get_or_insert(x1, z0));
        }

        for k in 0..ring.len() {
            let a = ring[k];
            let b = ring[(k + 1) % ring.len()];
            indices.push(center_idx);
            indices.push(a);
            indices.push(b);
        }
    }

    // Add watertight edge skirts along outer borders
    if options.skirt_depth_m > 0.0 {
        let depth = options.skirt_depth_m;
        let edges: [Vec<(u32, u32)>; 4] = [
            // North (gz == 0): traverse +X so outward is -Z
            {
                let mut pts: Vec<_> = vert_cache.keys().copied().filter(|&(_, gz)| gz == 0).collect();
                pts.sort_by_key(|&(gx, _)| gx);
                pts
            },
            // East (gx == grid_n): traverse +Z so outward is +X
            {
                let mut pts: Vec<_> = vert_cache.keys().copied().filter(|&(gx, _)| gx == grid_n).collect();
                pts.sort_by_key(|&(_, gz)| gz);
                pts
            },
            // South (gz == grid_n): traverse -X so outward is +Z
            {
                let mut pts: Vec<_> = vert_cache.keys().copied().filter(|&(_, gz)| gz == grid_n).collect();
                pts.sort_by(|a, b| b.0.cmp(&a.0));
                pts
            },
            // West (gx == 0): traverse -Z so outward is -X
            {
                let mut pts: Vec<_> = vert_cache.keys().copied().filter(|&(gx, _)| gx == 0).collect();
                pts.sort_by(|a, b| b.1.cmp(&a.1));
                pts
            },
        ];

        for edge in edges {
            if edge.len() < 2 {
                continue;
            }
            let mut skirt_verts = Vec::with_capacity(edge.len());
            for key in &edge {
                let top_idx = vert_cache[key];
                let mut p = positions[top_idx as usize];
                p[1] -= depth;
                for k in 0..3 {
                    pos_min[k] = pos_min[k].min(p[k]);
                    pos_max[k] = pos_max[k].max(p[k]);
                }
                let s_idx = positions.len() as u32;
                positions.push(p);
                normals.push(normals[top_idx as usize]);
                uvs.push(uvs[top_idx as usize]);
                uvs1.push(uvs1[top_idx as usize]);
                if let Some(ref mut cols) = colors {
                    cols.push(cols[top_idx as usize]);
                }
                skirt_verts.push((top_idx, s_idx));
            }
            for i in 0..(skirt_verts.len() - 1) {
                let (t0, b0) = skirt_verts[i];
                let (t1, b1) = skirt_verts[i + 1];
                indices.push(t0);
                indices.push(t1);
                indices.push(b0);
                indices.push(t1);
                indices.push(b1);
                indices.push(b0);
            }
        }
    }

    MeshBuffers {
        positions,
        normals,
        uvs,
        uvs1,
        colors,
        indices,
        pos_min,
        pos_max,
    }
}

fn has_finer_cell_at(leaves: &[QuadCell], px: u32, pz: u32, max_allowed_size: u32) -> bool {
    for c in leaves {
        if px >= c.x0 && px < c.x0 + c.size && pz >= c.z0 && pz < c.z0 + c.size {
            return c.size < max_allowed_size;
        }
    }
    false
}

pub fn save_mesh_buffers_obj(path: &Path, mesh: &MeshBuffers) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let file = File::create(path).map_err(|e| format!("Failed to create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(file);

    writeln!(w, "# Orogenax OBJ Terrain ({} verts, {} tris)", mesh.positions.len(), mesh.indices.len() / 3)
        .map_err(|e| e.to_string())?;
    for p in &mesh.positions {
        writeln!(w, "v {:.5} {:.5} {:.5}", p[0], p[1], p[2]).map_err(|e| e.to_string())?;
    }
    for uv in &mesh.uvs {
        writeln!(w, "vt {:.5} {:.5}", uv[0], 1.0 - uv[1]).map_err(|e| e.to_string())?;
    }
    for n in &mesh.normals {
        writeln!(w, "vn {:.5} {:.5} {:.5}", n[0], n[1], n[2]).map_err(|e| e.to_string())?;
    }
    for tri in mesh.indices.chunks_exact(3) {
        let a = tri[0] + 1;
        let b = tri[1] + 1;
        let c = tri[2] + 1;
        writeln!(w, "f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}").map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())
}

pub fn save_mesh_buffers_glb(path: &Path, mesh: &MeshBuffers) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let pos_bytes = bytemuck::cast_slice(&mesh.positions);
    let nrm_bytes = bytemuck::cast_slice(&mesh.normals);
    let uv0_bytes = bytemuck::cast_slice(&mesh.uvs);
    let uv1_bytes = bytemuck::cast_slice(&mesh.uvs1);
    let idx_bytes = bytemuck::cast_slice(&mesh.indices);

    let mut bin = Vec::with_capacity(
        pos_bytes.len() + nrm_bytes.len() + uv0_bytes.len() + uv1_bytes.len() + idx_bytes.len() + 16,
    );
    let pos_off = 0usize;
    bin.extend_from_slice(pos_bytes);
    let nrm_off = bin.len();
    bin.extend_from_slice(nrm_bytes);
    let uv0_off = bin.len();
    bin.extend_from_slice(uv0_bytes);
    let uv1_off = bin.len();
    bin.extend_from_slice(uv1_bytes);

    let col_info = if let Some(ref cols) = mesh.colors {
        let off = bin.len();
        let bytes = bytemuck::cast_slice(cols);
        bin.extend_from_slice(bytes);
        Some((off, bytes.len()))
    } else {
        None
    };

    let idx_off = bin.len();
    bin.extend_from_slice(idx_bytes);
    while bin.len() % 4 != 0 {
        bin.push(0);
    }

    let vcount = mesh.positions.len();
    let icount = mesh.indices.len();

    let mut buffer_views = vec![
        json!({ "buffer": 0, "byteOffset": pos_off, "byteLength": pos_bytes.len(), "target": 34962 }),
        json!({ "buffer": 0, "byteOffset": nrm_off, "byteLength": nrm_bytes.len(), "target": 34962 }),
        json!({ "buffer": 0, "byteOffset": uv0_off, "byteLength": uv0_bytes.len(), "target": 34962 }),
        json!({ "buffer": 0, "byteOffset": uv1_off, "byteLength": uv1_bytes.len(), "target": 34962 }),
    ];
    let mut accessors = vec![
        json!({
            "bufferView": 0,
            "componentType": 5126,
            "count": vcount,
            "type": "VEC3",
            "min": mesh.pos_min,
            "max": mesh.pos_max
        }),
        json!({ "bufferView": 1, "componentType": 5126, "count": vcount, "type": "VEC3" }),
        json!({ "bufferView": 2, "componentType": 5126, "count": vcount, "type": "VEC2" }),
        json!({ "bufferView": 3, "componentType": 5126, "count": vcount, "type": "VEC2" }),
    ];
    let mut attributes = json!({
        "POSITION": 0,
        "NORMAL": 1,
        "TEXCOORD_0": 2,
        "TEXCOORD_1": 3
    });

    if let Some((col_off, col_len)) = col_info {
        let bv_idx = buffer_views.len();
        buffer_views.push(json!({ "buffer": 0, "byteOffset": col_off, "byteLength": col_len, "target": 34962 }));
        accessors.push(json!({ "bufferView": bv_idx, "componentType": 5126, "count": vcount, "type": "VEC4" }));
        attributes["COLOR_0"] = json!(bv_idx);
    }

    let idx_bv = buffer_views.len();
    buffer_views.push(json!({ "buffer": 0, "byteOffset": idx_off, "byteLength": idx_bytes.len(), "target": 34963 }));
    accessors.push(json!({ "bufferView": idx_bv, "componentType": 5125, "count": icount, "type": "SCALAR" }));

    let gltf = json!({
        "asset": { "version": "2.0", "generator": "Orogenax" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0, "name": "OrogenaxMesh" }],
        "meshes": [{
            "primitives": [{
                "attributes": attributes,
                "indices": idx_bv
            }]
        }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": buffer_views,
        "accessors": accessors
    });

    let mut json_bytes = serde_json::to_vec(&gltf).map_err(|e| e.to_string())?;
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    out.extend_from_slice(&bin);

    std::fs::write(path, out).map_err(|e| format!("Failed to write {}: {e}", path.display()))
}

pub fn save_obj(
    path: &Path,
    heights: &[f32],
    width: u32,
    height: u32,
    mesh_res: u32,
    world_size: f32,
    height_scale: f32,
) -> Result<(), String> {
    let mesh = build_terrain_mesh(heights, width, height, mesh_res, world_size, height_scale);
    save_mesh_buffers_obj(path, &mesh)
}

pub fn save_glb(
    path: &Path,
    heights: &[f32],
    width: u32,
    height: u32,
    mesh_res: u32,
    world_size: f32,
    height_scale: f32,
) -> Result<(), String> {
    let mesh = build_terrain_mesh(heights, width, height, mesh_res, world_size, height_scale);
    save_mesh_buffers_glb(path, &mesh)
}

pub fn export_lod_chain_and_collision(
    output_dir: &Path,
    heights: &[f32],
    width: u32,
    height: u32,
    world_size: f32,
    height_scale: f32,
    options: &MeshExportOptions,
) -> Result<Vec<String>, String> {
    let mut written = Vec::new();
    let base_res = options.max_grid_res.clamp(32, 512).next_power_of_two();
    let base_err = options.error_threshold.max(0.05);
    let lod_factors: [(u32, f32); 5] = [
        (base_res, base_err),
        ((base_res / 2).max(32), base_err * 2.5),
        ((base_res / 4).max(16), base_err * 6.0),
        ((base_res / 8).max(16), base_err * 14.0),
        ((base_res / 16).max(16), base_err * 32.0),
    ];

    if options.export_lods {
        for (lod, (res_cap, err_thr)) in lod_factors.into_iter().enumerate() {
            let mut lod_opts = options.clone();
            lod_opts.max_grid_res = res_cap;
            lod_opts.error_threshold = err_thr;
            let mesh = build_adaptive_terrain_mesh(
                heights,
                width,
                height,
                &lod_opts,
                world_size,
                height_scale,
            );
            let fname = format!("terrain_lod{lod}.glb");
            save_mesh_buffers_glb(&output_dir.join(&fname), &mesh)?;
            written.push(fname);
        }
    }

    if options.export_collision {
        let col_opts = MeshExportOptions {
            mode: MeshExportMode::AdaptiveQuadtree,
            max_grid_res: 64,
            error_threshold: (base_err * 8.0).max(1.5),
            skirt_depth_m: 0.0,
            bake_vertex_colors: false,
            export_lods: false,
            export_collision: false,
        };
        let col_mesh = build_adaptive_terrain_mesh(
            heights,
            width,
            height,
            &col_opts,
            world_size,
            height_scale,
        );
        save_mesh_buffers_glb(&output_dir.join("terrain_collision.glb"), &col_mesh)?;
        save_mesh_buffers_obj(&output_dir.join("terrain_collision.obj"), &col_mesh)?;
        written.push("terrain_collision.glb".to_string());
        written.push("terrain_collision.obj".to_string());
    }

    Ok(written)
}
