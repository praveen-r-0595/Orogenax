use std::path::Path;

use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::core::seed::DeterministicRng;
use crate::core::WorldBounds;
use crate::engine::sculpt::sample_grid_bilinear;
use crate::graph::node::ScatterAlgorithm;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScatterInstance {
    pub asset_id: String,
    pub biome_id: u32,
    pub pos_xyz: [f32; 3],
    pub rot_quat: [f32; 4],
    pub rot_euler_deg: [f32; 3],
    pub scale_xyz: [f32; 3],
    pub color_tint: [f32; 3],
    pub seed: u32,
}

#[derive(Clone, Debug)]
pub struct AssetScatterParams {
    pub asset_id: String,
    pub algorithm: ScatterAlgorithm,
    pub min_spacing_m: f32,
    pub density: f32,
    pub min_elevation: f32,
    pub max_elevation: f32,
    pub min_slope_deg: f32,
    pub max_slope_deg: f32,
    pub normal_align: f32,
    pub scale_min: f32,
    pub scale_max: f32,
    pub ground_sink_m: f32,
    pub biome_id: u32,
    pub seed: u32,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ScatterPoint {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub scale: f32,
    pub rotation_rad: f32,
    pub type_id: u32,
}

fn hash_u32(mut x: u32) -> u32 {
    x = x.wrapping_mul(0x45d9_f3b);
    x ^= x >> 16;
    x = x.wrapping_mul(0x45d9_f3b);
    x ^ (x >> 16)
}

fn hash2_f32(ix: u32, iy: u32, seed: u32) -> f32 {
    let h = hash_u32(
        ix.wrapping_mul(374_761_393)
            ^ iy.wrapping_mul(668_265_263)
            ^ seed.wrapping_mul(1_442_695_041),
    );
    (h & 0x00ff_ffff) as f32 / 16_777_216.0
}

#[allow(clippy::too_many_arguments)]
pub fn generate_debris_scatter(
    heights: &[f32],
    mask: Option<&[f32]>,
    res: u32,
    min_slope: f32,
    max_slope: f32,
    density: f32,
    min_spacing: f32,
    rock_scale: f32,
    embed_strength: f32,
    seed: u32,
) -> (Vec<f32>, Vec<f32>, Vec<ScatterPoint>) {
    let n = res as usize;
    let total = n * n;
    if total == 0 || heights.len() != total {
        return (heights.to_vec(), vec![0.0; total], Vec::new());
    }

    let mut out_h = heights.to_vec();
    let mut density_mask = vec![0.0f32; total];
    let mut points = Vec::new();

    let cell = min_spacing.clamp(0.01, 0.25);
    let cells_per_side = (1.0 / cell).floor().max(2.0) as u32;
    let max_i = (res - 1) as f32;

    for cy in 0..cells_per_side {
        for cx in 0..cells_per_side {
            let jx = 0.15 + 0.70 * hash2_f32(cx, cy, seed);
            let jy = 0.15 + 0.70 * hash2_f32(cx, cy, seed.wrapping_add(17));
            let u = ((cx as f32 + jx) * cell).clamp(0.0, 1.0);
            let v = ((cy as f32 + jy) * cell).clamp(0.0, 1.0);

            let h = sample_grid_bilinear(heights, res, u, v);
            let eps = 1.0 / max_i.max(1.0);
            let hl = sample_grid_bilinear(heights, res, (u - eps).max(0.0), v);
            let hr = sample_grid_bilinear(heights, res, (u + eps).min(1.0), v);
            let hd = sample_grid_bilinear(heights, res, u, (v - eps).max(0.0));
            let hu = sample_grid_bilinear(heights, res, u, (v + eps).min(1.0));

            let dx = (hr - hl) * max_i * 0.35;
            let dy = (hu - hd) * max_i * 0.35;
            let slope_deg = (dx * dx + dy * dy).sqrt().atan().to_degrees();
            if slope_deg < min_slope || slope_deg > max_slope {
                continue;
            }

            let m_val = mask
                .map(|m| sample_grid_bilinear(m, res, u, v).clamp(0.0, 1.0))
                .unwrap_or(1.0);
            let roll = hash2_f32(cx, cy, seed.wrapping_add(97));
            if roll > density * m_val {
                continue;
            }

            let nrm = Vec3::new(-dx, 1.0, -dy).normalize_or_zero();
            let scale_jit = 0.65 + 0.7 * hash2_f32(cx, cy, seed.wrapping_add(193));
            let scale = rock_scale * scale_jit;
            let rot = hash2_f32(cx, cy, seed.wrapping_add(257)) * std::f32::consts::TAU;
            let type_id = (hash2_f32(cx, cy, seed.wrapping_add(311)) * 4.0) as u32 % 4;

            points.push(ScatterPoint {
                pos: [(u - 0.5) * 2.0, h, (v - 0.5) * 2.0],
                normal: [nrm.x, nrm.y, nrm.z],
                scale,
                rotation_rad: rot,
                type_id,
            });

            // Stamp rock bump into heightfield and density mask
            let r_uv = scale.max(1.0 / max_i);
            let r_px = (r_uv * max_i).ceil() as i32;
            let px_c = (u * max_i) as i32;
            let py_c = (v * max_i) as i32;
            for py in (py_c - r_px).max(0)..=(py_c + r_px).min(max_i as i32) {
                for px in (px_c - r_px).max(0)..=(px_c + r_px).min(max_i as i32) {
                    let du = px as f32 / max_i - u;
                    let dv = py as f32 / max_i - v;
                    let dist = (du * du + dv * dv).sqrt();
                    if dist <= r_uv {
                        let t = 1.0 - (dist / r_uv);
                        let bump = t * t * (3.0 - 2.0 * t);
                        let idx = (py as usize) * n + (px as usize);
                        out_h[idx] = (out_h[idx] + bump * embed_strength * scale_jit).clamp(-2.0, 4.0);
                        density_mask[idx] = density_mask[idx].max(bump);
                    }
                }
            }
        }
    }

    (out_h, density_mask, points)
}

fn bridson_poisson_2d(min_dist_uv: f32, k: u32, rng: &mut DeterministicRng) -> Vec<[f32; 2]> {
    let r = min_dist_uv.clamp(0.008, 0.35);
    let cell = r / std::f32::consts::SQRT_2;
    let gw = (1.0 / cell).ceil().max(2.0) as usize;
    let mut grid = vec![None::<usize>; gw * gw];
    let mut samples: Vec<[f32; 2]> = Vec::new();
    let mut active: Vec<usize> = Vec::new();

    let first = [0.2 + 0.6 * rng.next_f32(), 0.2 + 0.6 * rng.next_f32()];
    let gx = ((first[0] / cell) as usize).min(gw - 1);
    let gy = ((first[1] / cell) as usize).min(gw - 1);
    grid[gy * gw + gx] = Some(0);
    samples.push(first);
    active.push(0);

    let r2 = r * r;
    while !active.is_empty() && samples.len() < 12_000 {
        let pick = (rng.next_u32() as usize) % active.len();
        let center = samples[active[pick]];
        let mut found = false;

        for _ in 0..k {
            let ang = rng.next_f32() * std::f32::consts::TAU;
            let rad = r * (1.0 + rng.next_f32());
            let cand = [center[0] + rad * ang.cos(), center[1] + rad * ang.sin()];
            if cand[0] < 0.0 || cand[0] >= 1.0 || cand[1] < 0.0 || cand[1] >= 1.0 {
                continue;
            }
            let cgx = ((cand[0] / cell) as isize).clamp(0, gw as isize - 1);
            let cgy = ((cand[1] / cell) as isize).clamp(0, gw as isize - 1);

            let mut ok = true;
            for ny in (cgy - 2).max(0)..=(cgy + 2).min(gw as isize - 1) {
                for nx in (cgx - 2).max(0)..=(cgx + 2).min(gw as isize - 1) {
                    if let Some(other_idx) = grid[(ny as usize) * gw + (nx as usize)] {
                        let o = samples[other_idx];
                        let dx = cand[0] - o[0];
                        let dy = cand[1] - o[1];
                        if dx * dx + dy * dy < r2 {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok {
                    break;
                }
            }
            if ok {
                let id = samples.len();
                grid[(cgy as usize) * gw + (cgx as usize)] = Some(id);
                samples.push(cand);
                active.push(id);
                found = true;
                break;
            }
        }
        if !found {
            active.swap_remove(pick);
        }
    }
    samples
}

/// Procedural asset scattering supporting Bridson Poisson-Disk Blue-Noise, Jittered Grid & Clustered Patches,
/// filtering by elevation/slope/water/exclusion/density and generating quaternion transforms + preview mask.
#[allow(clippy::too_many_arguments)]
pub fn generate_asset_scatter(
    heights: &[f32],
    density_mask: Option<&[f32]>,
    exclusion_mask: Option<&[f32]>,
    water_depth: Option<&[f32]>,
    res: u32,
    bounds: &WorldBounds,
    params: &AssetScatterParams,
) -> (Vec<f32>, Vec<ScatterInstance>) {
    let n = res as usize;
    let total = n * n;
    let mut preview = vec![0.0f32; total];
    if total == 0 || heights.len() != total {
        return (preview, Vec::new());
    }

    let world_extent = bounds.size_xz_m.x.max(10.0);
    let min_spacing_uv = (params.min_spacing_m / world_extent).clamp(0.008, 0.35);
    let mut rng = DeterministicRng::new(params.seed as u64);

    let candidates: Vec<[f32; 2]> = match params.algorithm {
        ScatterAlgorithm::PoissonDisk => bridson_poisson_2d(min_spacing_uv, 24, &mut rng),
        ScatterAlgorithm::JitteredGrid => {
            let steps = (1.0 / min_spacing_uv).floor().clamp(2.0, 128.0) as usize;
            let cell = 1.0 / steps as f32;
            let mut pts = Vec::with_capacity(steps * steps);
            for y in 0..steps {
                for x in 0..steps {
                    let u = ((x as f32 + 0.15 + 0.7 * rng.next_f32()) * cell).clamp(0.0, 0.9999);
                    let v = ((y as f32 + 0.15 + 0.7 * rng.next_f32()) * cell).clamp(0.0, 0.9999);
                    pts.push([u, v]);
                }
            }
            pts
        }
        ScatterAlgorithm::ClusteredPatch => {
            let clusters = 12usize;
            let per_cluster = ((0.35 / (min_spacing_uv * min_spacing_uv)).sqrt() as usize).clamp(4, 160);
            let mut pts = Vec::with_capacity(clusters * per_cluster);
            let mut hubs = Vec::with_capacity(clusters);
            for _ in 0..clusters {
                hubs.push([0.1 + 0.8 * rng.next_f32(), 0.1 + 0.8 * rng.next_f32()]);
            }
            for hub in hubs {
                for _ in 0..per_cluster {
                    let ang = rng.next_f32() * std::f32::consts::TAU;
                    let r = min_spacing_uv * (0.5 + 4.5 * rng.next_f32().sqrt());
                    let u = hub[0] + r * ang.cos();
                    let v = hub[1] + r * ang.sin();
                    if (0.0..1.0).contains(&u) && (0.0..1.0).contains(&v) {
                        pts.push([u, v]);
                    }
                }
            }
            pts
        }
    };

    let cell_m_x = world_extent / (res.saturating_sub(1)).max(1) as f32;
    let h_range = bounds.elevation_range_m().max(1.0);
    let eps = 1.0 / (res.saturating_sub(1)).max(1) as f32;
    let max_i = (res.saturating_sub(1)) as f32;
    let sink_norm = params.ground_sink_m / h_range;

    let mut instances = Vec::new();
    for [u, v] in candidates {
        let h = sample_grid_bilinear(heights, res, u, v);
        if h < params.min_elevation || h > params.max_elevation {
            continue;
        }
        if let Some(ex) = exclusion_mask {
            if sample_grid_bilinear(ex, res, u, v) > 0.35 {
                continue;
            }
        }
        if let Some(wd) = water_depth {
            if sample_grid_bilinear(wd, res, u, v) > 0.05 {
                continue;
            }
        }

        let hl = sample_grid_bilinear(heights, res, (u - eps).max(0.0), v);
        let hr = sample_grid_bilinear(heights, res, (u + eps).min(1.0), v);
        let hd = sample_grid_bilinear(heights, res, u, (v - eps).max(0.0));
        let hu = sample_grid_bilinear(heights, res, u, (v + eps).min(1.0));
        let gx = (hr - hl) * h_range / (2.0 * cell_m_x).max(0.01);
        let gz = (hu - hd) * h_range / (2.0 * cell_m_x).max(0.01);
        let slope_deg = (gx * gx + gz * gz).sqrt().atan().to_degrees();
        if slope_deg < params.min_slope_deg || slope_deg > params.max_slope_deg {
            continue;
        }

        let m_val = density_mask
            .map(|m| sample_grid_bilinear(m, res, u, v).clamp(0.0, 1.0))
            .unwrap_or(1.0);
        if rng.next_f32() > params.density.clamp(0.0, 1.0) * m_val {
            continue;
        }

        let terrain_n = Vec3::new(-gx, 1.0, -gz).normalize_or_zero();
        let up = Vec3::Y
            .lerp(terrain_n, params.normal_align.clamp(0.0, 1.0))
            .normalize_or_zero();
        let yaw = rng.next_f32() * std::f32::consts::TAU;
        let q_align = glam::Quat::from_rotation_arc(Vec3::Y, up);
        let q = q_align * glam::Quat::from_rotation_y(yaw);
        let (rx, ry, rz) = q.to_euler(glam::EulerRot::YXZ);

        let s_t = (0.4 + 0.6 * m_val) * rng.next_f32();
        let uni_scale = params.scale_min + (params.scale_max - params.scale_min) * s_t;
        let tint_j = 0.85 + 0.30 * rng.next_f32();
        let inst_seed = rng.next_u32();

        instances.push(ScatterInstance {
            asset_id: params.asset_id.clone(),
            biome_id: params.biome_id,
            pos_xyz: [(u - 0.5) * 2.0, h - sink_norm, (v - 0.5) * 2.0],
            rot_quat: [q.x, q.y, q.z, q.w],
            rot_euler_deg: [rx.to_degrees(), ry.to_degrees(), rz.to_degrees()],
            scale_xyz: [uni_scale, uni_scale, uni_scale],
            color_tint: [
                (0.28 * tint_j).clamp(0.0, 1.0),
                (0.62 * tint_j).clamp(0.0, 1.0),
                (0.24 * tint_j).clamp(0.0, 1.0),
            ],
            seed: inst_seed,
        });

        let px = ((u * max_i).round() as usize).min(n - 1);
        let py = ((v * max_i).round() as usize).min(n - 1);
        preview[py * n + px] = 1.0;
    }

    (preview, instances)
}

pub fn save_scatter_json(path: &Path, instances: &[ScatterInstance]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let json = serde_json::to_string_pretty(instances).map_err(|e| e.to_string())?;
    std::fs::write(path, json).map_err(|e| e.to_string())
}

pub fn save_scatter_csv(path: &Path, instances: &[ScatterInstance]) -> Result<(), String> {
    use std::fmt::Write;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let mut s = String::from(
        "asset_id,biome_id,pos_x,pos_y,pos_z,quat_x,quat_y,quat_z,quat_w,scale_x,scale_y,scale_z,seed\n",
    );
    for it in instances {
        let _ = writeln!(
            s,
            "{},{},{:.5},{:.5},{:.5},{:.5},{:.5},{:.5},{:.5},{:.4},{:.4},{:.4},{}",
            it.asset_id.replace(',', "_"),
            it.biome_id,
            it.pos_xyz[0],
            it.pos_xyz[1],
            it.pos_xyz[2],
            it.rot_quat[0],
            it.rot_quat[1],
            it.rot_quat[2],
            it.rot_quat[3],
            it.scale_xyz[0],
            it.scale_xyz[1],
            it.scale_xyz[2],
            it.seed
        );
    }
    std::fs::write(path, s).map_err(|e| e.to_string())
}

pub fn save_scatter_binary(path: &Path, instances: &[ScatterInstance]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let mut buf = Vec::with_capacity(8 + instances.len() * 60);
    buf.extend_from_slice(b"ORSC");
    buf.extend_from_slice(&(instances.len() as u32).to_le_bytes());
    for it in instances {
        buf.extend_from_slice(&it.biome_id.to_le_bytes());
        buf.extend_from_slice(&it.seed.to_le_bytes());
        for f in it
            .pos_xyz
            .iter()
            .chain(it.rot_quat.iter())
            .chain(it.scale_xyz.iter())
            .chain(it.color_tint.iter())
        {
            buf.extend_from_slice(&f.to_le_bytes());
        }
    }
    std::fs::write(path, buf).map_err(|e| e.to_string())
}

