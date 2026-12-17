use rayon::prelude::*;

use crate::graph::node::{BuiltinStamp, StampBlendMode};

fn stamp_fbm(x: f32, y: f32, octaves: u32, seed: u32) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut freq = 1.0f32;
    let mut norm = 0.0f32;
    for i in 0..octaves {
        let px = x * freq;
        let py = y * freq;
        let ix = px.floor() as i32;
        let iy = py.floor() as i32;
        let fx = px - ix as f32;
        let fy = py - iy as f32;
        let ux = fx * fx * (3.0 - 2.0 * fx);
        let uy = fy * fy * (3.0 - 2.0 * fy);
        let h = |gx: i32, gy: i32| -> f32 {
            let mut z = (gx as u32).wrapping_mul(374761393)
                ^ (gy as u32).wrapping_mul(668265263)
                ^ (seed.wrapping_add(i * 53)).wrapping_mul(1274126177);
            z = (z ^ (z >> 13)).wrapping_mul(1274126177);
            ((z ^ (z >> 16)) & 0xffff) as f32 / 65535.0
        };
        let a = h(ix, iy);
        let b = h(ix + 1, iy);
        let c = h(ix, iy + 1);
        let d = h(ix + 1, iy + 1);
        let n = (a + (b - a) * ux) + ((c + (d - c) * ux) - (a + (b - a) * ux)) * uy;
        sum += n * amp;
        norm += amp;
        amp *= 0.5;
        freq *= 2.05;
    }
    sum / norm.max(1e-5)
}

pub fn generate_builtin_stamp(kind: BuiltinStamp, res: usize) -> Vec<f32> {
    let r = res.max(8);
    let denom = (r - 1) as f32;
    (0..r * r)
        .into_par_iter()
        .map(|idx| {
            let u = (idx % r) as f32 / denom;
            let v = (idx / r) as f32 / denom;
            let dx = (u - 0.5) * 2.0;
            let dy = (v - 0.5) * 2.0;
            let dist = (dx * dx + dy * dy).sqrt();
            let env = (1.0 - dist).clamp(0.0, 1.0);
            let smooth_env = env * env * (3.0 - 2.0 * env);
            match kind {
                BuiltinStamp::AlpinePeak => {
                    let ridge = 1.0 - (stamp_fbm(u * 4.5, v * 4.5, 5, 11) * 2.0 - 1.0).abs();
                    (smooth_env * (0.45 + 0.65 * ridge * ridge)).clamp(0.0, 1.0)
                }
                BuiltinStamp::Caldera => {
                    let rim = (-((dist - 0.42) / 0.14).powi(2)).exp();
                    let bowl = if dist < 0.42 {
                        -0.35 * (1.0 - (dist / 0.42).powf(1.6))
                    } else {
                        0.0
                    };
                    let tex = (stamp_fbm(u * 6.0, v * 6.0, 4, 29) - 0.5) * 0.18;
                    (smooth_env * 0.35 + rim * 0.72 + bowl + tex * smooth_env).clamp(0.0, 1.0)
                }
                BuiltinStamp::CanyonGorge => {
                    let meander = (v * 6.0).sin() * 0.18;
                    let d_chan = (dx - meander).abs();
                    let walls = (d_chan * 2.5).clamp(0.0, 1.0).powf(1.8);
                    let steps = (walls * 5.0).floor() / 5.0;
                    let slot = walls * 0.65 + steps * 0.35;
                    (smooth_env * (0.2 + 0.8 * slot)).clamp(0.0, 1.0)
                }
                BuiltinStamp::MesaButte => {
                    let warp = (stamp_fbm(u * 4.0, v * 4.0, 4, 41) - 0.5) * 0.18;
                    let d_m = dist + warp;
                    let cap = if d_m < 0.45 {
                        1.0
                    } else {
                        (1.0 - (d_m - 0.45) / 0.45).clamp(0.0, 1.0).powf(1.7)
                    };
                    (cap * smooth_env.sqrt()).clamp(0.0, 1.0)
                }
                BuiltinStamp::CraterRim => {
                    let angle = dy.atan2(dx);
                    let rays = (angle * 9.0 + stamp_fbm(u * 5.0, v * 5.0, 3, 73) * 2.0)
                        .sin()
                        .abs();
                    let rim = (-((dist - 0.52) / 0.10).powi(2)).exp();
                    (rim * 0.85 + smooth_env * rays * 0.25).clamp(0.0, 1.0)
                }
                BuiltinStamp::DuneField => {
                    let p = u * 8.0 + (stamp_fbm(u * 2.5, v * 2.5, 3, 89) - 0.5) * 0.9;
                    let f = p - p.floor();
                    let crest = if f < 0.72 { f / 0.72 } else { (1.0 - f) / 0.28 };
                    (smooth_env * crest.powf(0.85)).clamp(0.0, 1.0)
                }
            }
        })
        .collect()
}

fn sample_stamp_bilinear(stamp: &[f32], res: usize, u: f32, v: f32) -> f32 {
    if res < 2 || stamp.len() < res * res {
        return 0.0;
    }
    let max_i = (res - 1) as f32;
    let fx = u.clamp(0.0, 1.0) * max_i;
    let fy = v.clamp(0.0, 1.0) * max_i;
    let x0 = (fx.floor() as usize).min(res - 1);
    let y0 = (fy.floor() as usize).min(res - 1);
    let x1 = (x0 + 1).min(res - 1);
    let y1 = (y0 + 1).min(res - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let h00 = stamp[y0 * res + x0];
    let h10 = stamp[y0 * res + x1];
    let h01 = stamp[y1 * res + x0];
    let h11 = stamp[y1 * res + x1];
    let a = h00 + (h10 - h00) * tx;
    let b = h01 + (h11 - h01) * tx;
    a + (b - a) * ty
}

#[allow(clippy::too_many_arguments)]
pub fn apply_stamp_to_field(
    base: Option<&[f32]>,
    res: usize,
    stamp: &[f32],
    stamp_res: usize,
    center: [f32; 2],
    scale: f32,
    rotation_deg: f32,
    height_scale: f32,
    falloff_edge: f32,
    blend_mode: StampBlendMode,
) -> (Vec<f32>, Vec<f32>) {
    let n = res * res;
    let denom = (res.saturating_sub(1)).max(1) as f32;
    let sc = scale.clamp(0.03, 2.0);
    let ang = -rotation_deg.to_radians();
    let cos_a = ang.cos();
    let sin_a = ang.sin();
    let edge = falloff_edge.clamp(0.01, 0.5);

    let pairs: Vec<(f32, f32)> = (0..n)
        .into_par_iter()
        .map(|idx| {
            let base_h = base.and_then(|b| b.get(idx).copied()).unwrap_or(0.0);
            let u = (idx % res) as f32 / denom;
            let v = (idx / res) as f32 / denom;
            let dx = (u - center[0]) / sc;
            let dy = (v - center[1]) / sc;
            let rx = dx * cos_a - dy * sin_a + 0.5;
            let ry = dx * sin_a + dy * cos_a + 0.5;
            if rx < 0.0 || rx > 1.0 || ry < 0.0 || ry > 1.0 {
                return (base_h, 0.0);
            }
            let r_norm = ((rx - 0.5) * 2.0).hypot((ry - 0.5) * 2.0);
            let env = ((1.0 - r_norm) / (edge * 2.0)).clamp(0.0, 1.0);
            let mask = env * env * (3.0 - 2.0 * env);
            if mask <= 1e-5 {
                return (base_h, 0.0);
            }
            let s_val = sample_stamp_bilinear(stamp, stamp_res, rx, ry) * height_scale;
            let out_h = match blend_mode {
                StampBlendMode::Add => base_h + s_val * mask,
                StampBlendMode::Subtract => base_h - s_val * mask,
                StampBlendMode::Max => base_h.max(base_h * (1.0 - mask) + s_val * mask),
                StampBlendMode::Blend => base_h * (1.0 - mask) + s_val * mask,
            };
            (out_h, mask)
        })
        .collect();

    let mut heights = Vec::with_capacity(n);
    let mut masks = Vec::with_capacity(n);
    for (h, m) in pairs {
        heights.push(h);
        masks.push(m);
    }
    (heights, masks)
}
