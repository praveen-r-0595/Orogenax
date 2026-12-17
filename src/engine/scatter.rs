use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::engine::sculpt::sample_grid_bilinear;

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
