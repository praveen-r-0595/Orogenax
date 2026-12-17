use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use glam::Vec3;
use serde_json::json;

struct MeshBuffers {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
    pos_min: [f32; 3],
    pos_max: [f32; 3],
}

fn sample_height_bilinear(data: &[f32], width: u32, height: u32, u: f32, v: f32) -> f32 {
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
    a + (b - a) * ty
}

fn build_terrain_mesh(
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
    let mut pos_min = [f32::INFINITY; 3];
    let mut pos_max = [f32::NEG_INFINITY; 3];

    let step_world = world_size / (n - 1) as f32;
    let eps = 1.0 / (n - 1) as f32;

    for z in 0..n {
        let v = z as f32 / (n - 1) as f32;
        let pz = (v - 0.5) * world_size;
        for x in 0..n {
            let u = x as f32 / (n - 1) as f32;
            let px = (u - 0.5) * world_size;
            let py = sample_height_bilinear(heights, width, height, u, v) * height_scale;

            let hl = sample_height_bilinear(heights, width, height, u - eps, v) * height_scale;
            let hr = sample_height_bilinear(heights, width, height, u + eps, v) * height_scale;
            let hd = sample_height_bilinear(heights, width, height, u, v - eps) * height_scale;
            let hu = sample_height_bilinear(heights, width, height, u, v + eps) * height_scale;

            let nrm = Vec3::new(hl - hr, 2.0 * step_world, hd - hu).normalize_or_zero();
            let p = [px, py, pz];
            for k in 0..3 {
                pos_min[k] = pos_min[k].min(p[k]);
                pos_max[k] = pos_max[k].max(p[k]);
            }
            positions.push(p);
            normals.push([nrm.x, nrm.y, nrm.z]);
            uvs.push([u, v]);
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
        indices,
        pos_min,
        pos_max,
    }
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
    let file = File::create(path).map_err(|e| format!("Failed to create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(file);

    writeln!(w, "# MatGen OBJ Terrain ({mesh_res}x{mesh_res})").map_err(|e| e.to_string())?;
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

    let pos_bytes = bytemuck::cast_slice(&mesh.positions);
    let nrm_bytes = bytemuck::cast_slice(&mesh.normals);
    let uv_bytes = bytemuck::cast_slice(&mesh.uvs);
    let idx_bytes = bytemuck::cast_slice(&mesh.indices);

    let pos_off = 0usize;
    let nrm_off = pos_off + pos_bytes.len();
    let uv_off = nrm_off + nrm_bytes.len();
    let idx_off = uv_off + uv_bytes.len();
    let mut bin = Vec::with_capacity(idx_off + idx_bytes.len() + 4);
    bin.extend_from_slice(pos_bytes);
    bin.extend_from_slice(nrm_bytes);
    bin.extend_from_slice(uv_bytes);
    bin.extend_from_slice(idx_bytes);
    while bin.len() % 4 != 0 {
        bin.push(0);
    }

    let vcount = mesh.positions.len();
    let icount = mesh.indices.len();

    let gltf = json!({
        "asset": { "version": "2.0", "generator": "MatGen" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0, "name": "MatGenTerrain" }],
        "meshes": [{
            "primitives": [{
                "attributes": {
                    "POSITION": 0,
                    "NORMAL": 1,
                    "TEXCOORD_0": 2
                },
                "indices": 3
            }]
        }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": pos_off, "byteLength": pos_bytes.len(), "target": 34962 },
            { "buffer": 0, "byteOffset": nrm_off, "byteLength": nrm_bytes.len(), "target": 34962 },
            { "buffer": 0, "byteOffset": uv_off, "byteLength": uv_bytes.len(), "target": 34962 },
            { "buffer": 0, "byteOffset": idx_off, "byteLength": idx_bytes.len(), "target": 34963 }
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": vcount,
                "type": "VEC3",
                "min": mesh.pos_min,
                "max": mesh.pos_max
            },
            {
                "bufferView": 1,
                "componentType": 5126,
                "count": vcount,
                "type": "VEC3"
            },
            {
                "bufferView": 2,
                "componentType": 5126,
                "count": vcount,
                "type": "VEC2"
            },
            {
                "bufferView": 3,
                "componentType": 5125,
                "count": icount,
                "type": "SCALAR"
            }
        ]
    });

    let mut json_bytes = serde_json::to_vec(&gltf).map_err(|e| e.to_string())?;
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total_len);
    // GLB header: magic "glTF", version 2, totalLength
    out.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    // JSON chunk
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    out.extend_from_slice(&json_bytes);
    // BIN chunk
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    out.extend_from_slice(&bin);

    std::fs::write(path, out).map_err(|e| format!("Failed to write {}: {e}", path.display()))
}
