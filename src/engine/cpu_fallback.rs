use rayon::prelude::*;

use crate::core::derive_node_seed_u32;
use crate::engine::droplet_erosion::{simulate_droplet_erosion, DropletParams};
use crate::engine::gameplay::{evaluate_poi_zone, evaluate_spline_node};
use crate::engine::hydrology::solve_hydrology;
use crate::graph::node::{
    CombineMode, CompareOp, CurvatureMode, DistanceMetric, EdgeMode, FalloffShape, FractalMode,
    GeoPrimitiveKind, GradientKind, NoiseBasis, ShaperMode, TerrainNode, VoronoiMode,
};
use crate::graph::{upstream_in_snarl, GraphDoc, MacroDef};

#[inline]
fn hash_u32(mut x: u32) -> u32 {
    x = ((x >> 16) ^ x).wrapping_mul(0x45d9_f3bu32);
    x = ((x >> 16) ^ x).wrapping_mul(0x45d9_f3bu32);
    (x >> 16) ^ x
}

#[inline]
fn hash2_u32(ix: i32, iy: i32, seed: u32) -> u32 {
    let ux = (ix as u32).wrapping_mul(374_761_393u32);
    let uy = (iy as u32).wrapping_mul(668_265_263u32);
    hash_u32(ux ^ uy ^ seed.wrapping_mul(1_442_695_041u32))
}

#[inline]
fn grad2(ix: i32, iy: i32, fx: f32, fy: f32, seed: u32) -> f32 {
    let h = hash2_u32(ix, iy, seed) & 15u32;
    let ang = h as f32 * 0.3926990817_f32; // 2*PI / 16
    ang.cos() * fx + ang.sin() * fy
}

#[inline]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
pub fn cpu_perlin2d(px: f32, py: f32, seed: u32) -> f32 {
    let ix = px.floor() as i32;
    let iy = py.floor() as i32;
    let fx = px - ix as f32;
    let fy = py - iy as f32;
    let u = fade(fx);
    let v = fade(fy);

    let n00 = grad2(ix, iy, fx, fy, seed);
    let n10 = grad2(ix + 1, iy, fx - 1.0, fy, seed);
    let n01 = grad2(ix, iy + 1, fx, fy - 1.0, seed);
    let n11 = grad2(ix + 1, iy + 1, fx - 1.0, fy - 1.0, seed);

    let nx0 = n00 + (n10 - n00) * u;
    let nx1 = n01 + (n11 - n01) * u;
    (nx0 + (nx1 - nx0) * v).mul_add(0.70710678, 0.5).clamp(0.0, 1.0)
}

/// CPU `rayon` parity implementation matching WGSL `cs_perlin` + `fbm2d`.
pub fn cpu_perlin_fbm(
    res: u32,
    scale: f32,
    octaves: u32,
    persistence: f32,
    lacunarity: f32,
    seed: u32,
    offset: [f32; 2],
    world: [f32; 4],
) -> Vec<f32> {
    let n = res as usize;
    let denom = (n.saturating_sub(1)).max(1) as f32;
    let oct = octaves.min(12);
    let mut rows: Vec<f32> = Vec::with_capacity(n * n);
    let row_chunks: Vec<Vec<f32>> = (0..n)
        .into_par_iter()
        .map(|y| {
            let v = world[1] + (y as f32 / denom) * world[3];
            let py0 = (v + offset[1]) * scale;
            let mut row = Vec::with_capacity(n);
            for x in 0..n {
                let u = world[0] + (x as f32 / denom) * world[2];
                let px0 = (u + offset[0]) * scale;
                let mut sum = 0.0f32;
                let mut amp = 0.5f32;
                let mut qx = px0;
                let mut qy = py0;
                let mut norm = 0.0f32;
                for i in 0..oct {
                    sum += cpu_perlin2d(qx, qy, seed.wrapping_add(i * 37)) * amp;
                    norm += amp;
                    amp *= persistence;
                    let nx = (qx * 0.8 - qy * 0.6) * lacunarity;
                    let ny = (qx * 0.6 + qy * 0.8) * lacunarity;
                    qx = nx;
                    qy = ny;
                }
                row.push(sum / norm.max(1e-5));
            }
            row
        })
        .collect();
    for r in row_chunks {
        rows.extend_from_slice(&r);
    }
    rows
}

pub fn cpu_combine_with_smoothness(
    a: &[f32],
    b: &[f32],
    mask: Option<&[f32]>,
    mode: CombineMode,
    ratio: f32,
    smoothness: f32,
) -> Vec<f32> {
    let k = smoothness.max(1e-4);
    let sharp = smoothness.max(0.02);
    (0..a.len())
        .into_par_iter()
        .map(|i| {
            let va = a[i];
            let vb = b.get(i).copied().unwrap_or(0.0);
            let m = mask.and_then(|m| m.get(i).copied()).unwrap_or(1.0).clamp(0.0, 1.0);
            let t = ratio * m;
            let res_val = match mode {
                CombineMode::Add => va + vb * t,
                CombineMode::Subtract => va - vb * t,
                CombineMode::Multiply => va + (va * vb - va) * t,
                CombineMode::Max => va + (va.max(vb) - va) * t,
                CombineMode::Min => va + (va.min(vb) - va) * t,
                CombineMode::Screen => {
                    let scr = 1.0 - (1.0 - va.clamp(0.0, 1.0)) * (1.0 - vb.clamp(0.0, 1.0));
                    va + (scr - va) * t
                }
                CombineMode::Overlay => {
                    let ac = va.clamp(0.0, 1.0);
                    let bc = vb.clamp(0.0, 1.0);
                    let ov = if ac < 0.5 {
                        2.0 * ac * bc
                    } else {
                        1.0 - 2.0 * (1.0 - ac) * (1.0 - bc)
                    };
                    va + (ov - va) * t
                }
                CombineMode::Blend => va + (vb - va) * t,
                CombineMode::Divide => {
                    let denom = if vb >= 0.0 {
                        vb.abs().max(1e-4)
                    } else {
                        -vb.abs().max(1e-4)
                    };
                    let q = (va / denom).clamp(-1.0, 2.0);
                    va + (q - va) * t
                }
                CombineMode::Average => va + (0.5 * (va + vb) - va) * t,
                CombineMode::SmoothMin => {
                    let h = (k - (va - vb).abs()).max(0.0) / k;
                    let smin_v = va.min(vb) - h * h * k * 0.25;
                    va + (smin_v - va) * t
                }
                CombineMode::SmoothMax => {
                    let h = (k - (va - vb).abs()).max(0.0) / k;
                    let smax_v = va.max(vb) + h * h * k * 0.25;
                    va + (smax_v - va) * t
                }
                CombineMode::Difference => va + ((va - vb).abs() - va) * t,
                CombineMode::HeightBlend => {
                    let ma = va + (1.0 - t);
                    let mb = vb + t;
                    let mx = ma.max(mb);
                    let wa = ((ma - mx) / sharp).exp();
                    let wb = ((mb - mx) / sharp).exp();
                    (va * wa + vb * wb) / (wa + wb).max(1e-5)
                }
                CombineMode::SignedAdd => va + (vb - 0.5) * 2.0 * t,
                CombineMode::SoftLight => {
                    let ac = va.clamp(0.0, 1.0);
                    let bc = vb.clamp(0.0, 1.0);
                    let sl = (1.0 - 2.0 * bc) * ac * ac + 2.0 * bc * ac;
                    va + (sl - va) * t
                }
                CombineMode::HardLight => {
                    let ac = va.clamp(0.0, 1.0);
                    let bc = vb.clamp(0.0, 1.0);
                    let hl = if bc < 0.5 {
                        2.0 * ac * bc
                    } else {
                        1.0 - 2.0 * (1.0 - ac) * (1.0 - bc)
                    };
                    va + (hl - va) * t
                }
                CombineMode::Exclusion => {
                    let ac = va.clamp(0.0, 1.0);
                    let bc = vb.clamp(0.0, 1.0);
                    let ex = ac + bc - 2.0 * ac * bc;
                    va + (ex - va) * t
                }
                CombineMode::Dodge => {
                    let ac = va.clamp(0.0, 1.0);
                    let bc = vb.clamp(0.0, 1.0);
                    let dg = if bc < 0.999 {
                        (ac / (1.0 - bc).max(1e-3)).clamp(0.0, 1.5)
                    } else {
                        1.5
                    };
                    va + (dg - va) * t
                }
                CombineMode::Burn => {
                    let ac = va.clamp(0.0, 1.0);
                    let bc = vb.clamp(0.0, 1.0);
                    let bn = if bc > 0.001 {
                        (1.0 - (1.0 - ac) / bc.max(1e-3)).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    va + (bn - va) * t
                }
                CombineMode::LinearLight => {
                    let ac = va.clamp(0.0, 1.0);
                    let bc = vb.clamp(0.0, 1.0);
                    let ll = (ac + 2.0 * bc - 1.0).clamp(0.0, 1.5);
                    va + (ll - va) * t
                }
                CombineMode::PinLight => {
                    let ac = va.clamp(0.0, 1.0);
                    let bc = vb.clamp(0.0, 1.0);
                    let pl = if bc < 0.5 {
                        ac.min(2.0 * bc)
                    } else {
                        ac.max(2.0 * (bc - 0.5))
                    };
                    va + (pl - va) * t
                }
                CombineMode::Hypotenuse => {
                    let ax = va.max(0.0);
                    let bx = vb.max(0.0);
                    let hyp = (ax * ax + bx * bx).sqrt();
                    va + (hyp - va) * t
                }
                CombineMode::Power => {
                    let exp_v = 1.0 + (0.25 + vb.clamp(0.0, 1.0) * 2.5 - 1.0) * t;
                    va.clamp(1e-4, 2.0).powf(exp_v)
                }
            };
            res_val.clamp(-1.0, 2.0)
        })
        .collect()
}

pub fn cpu_combine(a: &[f32], b: &[f32], mask: Option<&[f32]>, mode: CombineMode, ratio: f32) -> Vec<f32> {
    cpu_combine_with_smoothness(a, b, mask, mode, ratio, 0.15)
}

pub fn cpu_gaussian_blur(input: &[f32], res: usize, radius: f32, iterations: u32) -> Vec<f32> {
    let total = res * res;
    if res < 2 || input.len() != total {
        return input.to_vec();
    }
    let r = (radius.round() as isize).clamp(1, 8);
    let mut cur = input.to_vec();
    for _ in 0..iterations.clamp(1, 16) {
        let horiz: Vec<Vec<f32>> = (0..res)
            .into_par_iter()
            .map(|y| {
                let mut row = vec![0.0f32; res];
                for x in 0..res {
                    let mut sum = 0.0f32;
                    let mut wsum = 0.0f32;
                    for dx in -r..=r {
                        let sx = (x as isize + dx).clamp(0, res as isize - 1) as usize;
                        let w = (-((dx * dx) as f32) / (2.0 * radius.max(0.5).powi(2))).exp();
                        sum += cur[y * res + sx] * w;
                        wsum += w;
                    }
                    row[x] = sum / wsum.max(1e-5);
                }
                row
            })
            .collect();
        let mut h_flat = Vec::with_capacity(total);
        for row in horiz {
            h_flat.extend_from_slice(&row);
        }
        let vert: Vec<Vec<f32>> = (0..res)
            .into_par_iter()
            .map(|y| {
                let mut row = vec![0.0f32; res];
                for x in 0..res {
                    let mut sum = 0.0f32;
                    let mut wsum = 0.0f32;
                    for dy in -r..=r {
                        let sy = (y as isize + dy).clamp(0, res as isize - 1) as usize;
                        let w = (-((dy * dy) as f32) / (2.0 * radius.max(0.5).powi(2))).exp();
                        sum += h_flat[sy * res + x] * w;
                        wsum += w;
                    }
                    row[x] = sum / wsum.max(1e-5);
                }
                row
            })
            .collect();
        cur.clear();
        for row in vert {
            cur.extend_from_slice(&row);
        }
    }
    cur
}

pub fn cpu_thermal_erosion(input: &[f32], res: usize, iterations: u32, talus_angle_deg: f32, strength: f32) -> Vec<f32> {
    let total = res * res;
    if res < 3 || input.len() != total {
        return input.to_vec();
    }
    let mut cur = input.to_vec();
    crate::engine::droplet_erosion::thermal_stabilize_cpu(
        &mut cur,
        res,
        iterations.clamp(1, 96),
        talus_angle_deg,
        strength,
    );
    cur
}

/// Evaluate the primary sheet's graph to Output Heightfield purely on CPU (`rayon`) fallback.
pub fn cpu_evaluate_heightfield(doc: &GraphDoc, resolution: u32) -> Result<Vec<f32>, String> {
    let Some(snarl) = doc.snarl_at(doc.active_sheet) else {
        return Err("Missing active graph sheet".into());
    };
    let world = doc.world_bounds.uniform_world(resolution, resolution);
    cpu_eval_snarl(doc, snarl, resolution, world, &[], None, 0)
}

#[inline]
fn smoothstep_cpu(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn cpu_fbm3(px: f32, py: f32, seed: u32) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut freq = 1.0f32;
    let mut norm = 0.0f32;
    for i in 0..3u32 {
        sum += cpu_perlin2d(px * freq, py * freq, seed.wrapping_add(i * 37)) * amp;
        norm += amp;
        amp *= 0.5;
        freq *= 2.0;
    }
    sum / norm.max(1e-5)
}

#[inline]
fn cpu_voronoi2d(
    px: f32,
    py: f32,
    jitter: f32,
    metric: DistanceMetric,
    seed: u32,
) -> (f32, f32, f32) {
    let ix = px.floor() as i32;
    let iy = py.floor() as i32;
    let fx = px - ix as f32;
    let fy = py - iy as f32;
    let mut d1 = 10.0f32;
    let mut d2 = 10.0f32;
    let mut cell_h = 0.0f32;
    for dy in -1..=1 {
        for dx in -1..=1 {
            let cx = ix + dx;
            let cy = iy + dy;
            let h1 = hash2_u32(cx, cy, seed);
            let h2 = hash2_u32(cx, cy, seed ^ 0x9e37_79b9u32);
            let jx = (h1 & 0xffff) as f32 / 65535.0;
            let jy = (h2 & 0xffff) as f32 / 65535.0;
            let ox = dx as f32 + 0.5 + (jx - 0.5) * jitter;
            let oy = dy as f32 + 0.5 + (jy - 0.5) * jitter;
            let rx = ox - fx;
            let ry = oy - fy;
            let d = match metric {
                DistanceMetric::Euclidean => (rx * rx + ry * ry).sqrt(),
                DistanceMetric::Manhattan => rx.abs() + ry.abs(),
                DistanceMetric::Chebyshev => rx.abs().max(ry.abs()),
            };
            if d < d1 {
                d2 = d1;
                d1 = d;
                cell_h = ((h1 >> 16) & 0xffff) as f32 / 65535.0;
            } else if d < d2 {
                d2 = d;
            }
        }
    }
    (d1, d2, cell_h)
}

#[inline]
fn cpu_sample_bilinear(field: &[f32], res: usize, u: f32, v: f32) -> f32 {
    let max_i = (res.saturating_sub(1)) as f32;
    let px = u.clamp(0.0, 1.0) * max_i;
    let py = v.clamp(0.0, 1.0) * max_i;
    let x0 = (px.floor() as usize).min(res - 1);
    let y0 = (py.floor() as usize).min(res - 1);
    let x1 = (x0 + 1).min(res - 1);
    let y1 = (y0 + 1).min(res - 1);
    let fx = px - x0 as f32;
    let fy = py - y0 as f32;
    let h00 = field[y0 * res + x0];
    let h10 = field[y0 * res + x1];
    let h01 = field[y1 * res + x0];
    let h11 = field[y1 * res + x1];
    let a = h00 + (h10 - h00) * fx;
    let b = h01 + (h11 - h01) * fx;
    a + (b - a) * fy
}

fn cpu_eval_snarl(
    doc: &GraphDoc,
    snarl: &egui_snarl::Snarl<TerrainNode>,
    resolution: u32,
    world: [f32; 4],
    macro_inputs: &[(egui_snarl::NodeId, usize, Vec<f32>)],
    macro_output: Option<(egui_snarl::NodeId, usize)>,
    depth: usize,
) -> Result<Vec<f32>, String> {
    let n = resolution as usize;
    let total = n * n;
    let denom = (n.saturating_sub(1)).max(1) as f32;
    let order = crate::graph::topo_order(snarl);
    let mut cache: std::collections::HashMap<(egui_snarl::NodeId, usize), Vec<f32>> =
        std::collections::HashMap::new();
    let mut portals: std::collections::HashMap<String, Vec<f32>> = std::collections::HashMap::new();

    for nid in order {
        let Some(node) = snarl.get_node(nid) else {
            continue;
        };
        let get_in = |idx: usize,
                      cache: &std::collections::HashMap<(egui_snarl::NodeId, usize), Vec<f32>>| {
            if let Some(out_pin) = upstream_in_snarl(snarl, nid, idx) {
                cache.get(&(out_pin.node, out_pin.output)).cloned()
            } else {
                macro_inputs
                    .iter()
                    .find(|(t_nid, t_in, _)| *t_nid == nid && *t_in == idx)
                    .map(|(_, _, v)| v.clone())
            }
        };
        if macro_output.is_none() && matches!(node, TerrainNode::Output) {
            return get_in(0, &cache).ok_or_else(|| "Output node Height pin unconnected".to_string());
        }
        match node {
            TerrainNode::Perlin {
                scale,
                octaves,
                persistence,
                lacunarity,
                seed,
                offset,
            } => {
                let derived = derive_node_seed_u32(doc.world_seed, 0, 0, *seed);
                let f = cpu_perlin_fbm(
                    resolution,
                    *scale,
                    *octaves,
                    *persistence,
                    *lacunarity,
                    derived,
                    *offset,
                    world,
                );
                cache.insert((nid, 0), f);
            }
            TerrainNode::Ridged {
                scale,
                octaves,
                lacunarity,
                gain,
                sharpness,
                seed,
            } => {
                let sd = derive_node_seed_u32(doc.world_seed, 0, 0, *seed);
                let oct = (*octaves).clamp(1, 10);
                let vals: Vec<f32> = (0..total)
                    .into_par_iter()
                    .map(|i| {
                        let u = world[0] + ((i % n) as f32 / denom) * world[2];
                        let v = world[1] + ((i / n) as f32 / denom) * world[3];
                        let mut sum = 0.0f32;
                        let mut amp = 0.5f32;
                        let mut qx = u * *scale;
                        let mut qy = v * *scale;
                        let mut weight = 1.0f32;
                        let mut norm = 0.0f32;
                        for o in 0..oct {
                            let nval = cpu_perlin2d(qx, qy, sd.wrapping_add(o * 53)) * 2.0 - 1.0;
                            let r = (1.0 - (nval * nval + 0.008).sqrt())
                                .max(0.0)
                                .clamp(0.0, 1.0)
                                .powf(sharpness.max(0.1))
                                * weight;
                            weight = 1.0 - (-r * 2.4).exp();
                            sum += r * amp;
                            norm += amp;
                            let nx = (qx * 0.8 - qy * 0.6) * *lacunarity;
                            let ny = (qx * 0.6 + qy * 0.8) * *lacunarity;
                            qx = nx;
                            qy = ny;
                            amp *= *gain;
                        }
                        (sum / norm.max(1e-5)).clamp(0.0, 1.0)
                    })
                    .collect();
                cache.insert((nid, 0), vals);
            }
            TerrainNode::Voronoi {
                scale,
                jitter,
                mode,
                metric,
                invert,
                seed,
            } => {
                let sd = derive_node_seed_u32(doc.world_seed, 0, 0, *seed);
                let vals: Vec<f32> = (0..total)
                    .into_par_iter()
                    .map(|i| {
                        let u = world[0] + ((i % n) as f32 / denom) * world[2];
                        let v = world[1] + ((i / n) as f32 / denom) * world[3];
                        let (d1, d2, _ch) = cpu_voronoi2d(u * *scale, v * *scale, *jitter, *metric, sd);
                        let raw = match mode {
                            VoronoiMode::F1 => d1,
                            VoronoiMode::F2 => d2 * 0.7,
                            VoronoiMode::F2MinusF1 => (d2 - d1).max(0.0),
                            VoronoiMode::SmoothF1 => d1.powf(1.25),
                        }
                        .clamp(0.0, 1.0);
                        if *invert { 1.0 - raw } else { raw }
                    })
                    .collect();
                cache.insert((nid, 0), vals);
            }
            TerrainNode::Noise {
                basis,
                fractal,
                scale_m,
                octaves,
                persistence,
                lacunarity,
                anisotropy,
                rotation_deg,
                offset,
                seed,
            } => {
                let sd = derive_node_seed_u32(doc.world_seed, 0, 0, *seed);
                let world_ref = doc.world_bounds.size_xz_m.x.max(10.0);
                let freq_base = (world_ref / scale_m.max(1.0)).clamp(0.5, 64.0);
                let rot = rotation_deg.to_radians();
                let (cs, sn) = (rot.cos(), rot.sin());
                let aniso = anisotropy.max(0.1);
                let oct = (*octaves).clamp(1, 10);
                let vals: Vec<f32> = (0..total)
                    .into_par_iter()
                    .map(|i| {
                        let u = world[0] + ((i % n) as f32 / denom) * world[2] - 0.5 + offset[0];
                        let v = world[1] + ((i / n) as f32 / denom) * world[3] - 0.5 + offset[1];
                        let ru = (u * cs - v * sn) * freq_base;
                        let rv = (u * sn + v * cs) * freq_base * aniso;
                        let mut sum = 0.0f32;
                        let mut amp = 0.5f32;
                        let mut freq = 1.0f32;
                        let mut norm = 0.0f32;
                        for o in 0..oct {
                            let sample_base = match basis {
                                NoiseBasis::Worley => {
                                    let (d1, _, _) = cpu_voronoi2d(ru * freq, rv * freq, 0.9, DistanceMetric::Euclidean, sd.wrapping_add(o * 53));
                                    d1.clamp(0.0, 1.0)
                                }
                                NoiseBasis::Curl => {
                                    let a = cpu_perlin2d(ru * freq, rv * freq, sd.wrapping_add(o * 37));
                                    let b = cpu_perlin2d(ru * freq + 5.2, rv * freq + 1.3, sd.wrapping_add(o * 37 + 19));
                                    ((a - b) * 0.5 + 0.5).clamp(0.0, 1.0)
                                }
                                _ => cpu_perlin2d(ru * freq, rv * freq, sd.wrapping_add(o * 37)),
                            };
                            let val = match fractal {
                                FractalMode::Ridged => 1.0 - (sample_base * 2.0 - 1.0).abs(),
                                FractalMode::Billow => (sample_base * 2.0 - 1.0).abs(),
                                _ => sample_base,
                            };
                            sum += val * amp;
                            norm += amp;
                            freq *= *lacunarity;
                            amp *= *persistence;
                        }
                        (sum / norm.max(1e-5)).clamp(0.0, 1.0)
                    })
                    .collect();
                cache.insert((nid, 0), vals);
            }
            TerrainNode::Mountain {
                scale,
                height,
                ridge_strength,
                falloff,
                seed,
            } => {
                let sd = derive_node_seed_u32(doc.world_seed, 0, 0, *seed);
                let vals: Vec<f32> = (0..total)
                    .into_par_iter()
                    .map(|i| {
                        let u = world[0] + ((i % n) as f32 / denom) * world[2];
                        let v = world[1] + ((i / n) as f32 / denom) * world[3];
                        let d = ((u - 0.5) * 2.0).hypot((v - 0.5) * 2.0);
                        let env = (1.0 - d).max(0.0).powf(falloff.max(0.25));
                        let fbm = cpu_fbm3(u * *scale, v * *scale, sd);
                        let ridge = 1.0 - (cpu_fbm3(u * *scale * 1.6, v * *scale * 1.6, sd ^ 0x51a7) * 2.0 - 1.0).abs();
                        let mix_n = fbm * (1.0 - ridge_strength.clamp(0.0, 1.0)) + ridge * ridge_strength.clamp(0.0, 1.0);
                        (env * (0.35 + mix_n * 0.95) * *height).clamp(0.0, 1.5)
                    })
                    .collect();
                cache.insert((nid, 0), vals);
            }
            TerrainNode::Crater {
                radius,
                rim_height,
                rim_width,
                floor_depth,
                breakup,
                seed,
            } => {
                let sd = derive_node_seed_u32(doc.world_seed, 0, 0, *seed);
                let r_c = radius.max(0.04);
                let rw = rim_width.max(0.02);
                let vals: Vec<f32> = (0..total)
                    .into_par_iter()
                    .map(|i| {
                        let u = world[0] + ((i % n) as f32 / denom) * world[2];
                        let v = world[1] + ((i / n) as f32 / denom) * world[3];
                        let n_b = (cpu_fbm3(u * 8.0, v * 8.0, sd) - 0.5) * 0.14 * *breakup;
                        let d = (u - 0.5).hypot(v - 0.5) + n_b;
                        let bowl = if d < r_c {
                            let t = d / r_c;
                            -floor_depth * (1.0 - t * t)
                        } else {
                            0.0
                        };
                        let rim_d = (d - r_c) / rw;
                        let rim = rim_height * (-(rim_d * rim_d)).exp();
                        (0.35 + bowl + rim).clamp(0.0, 1.5)
                    })
                    .collect();
                cache.insert((nid, 0), vals);
            }
            TerrainNode::GeoPrimitive {
                kind,
                scale_m,
                height,
                sharpness,
                asymmetry,
                detail,
                angle_deg,
                seed,
            } => {
                let sd = derive_node_seed_u32(doc.world_seed, 0, 0, *seed);
                let world_ref = doc.world_bounds.size_xz_m.x.max(10.0);
                let sc = (world_ref / scale_m.max(10.0)).clamp(0.5, 16.0);
                let ang = angle_deg.to_radians();
                let (cs, sn) = (ang.cos(), ang.sin());
                let vals: Vec<f32> = (0..total)
                    .into_par_iter()
                    .map(|i| {
                        let u = world[0] + ((i % n) as f32 / denom) * world[2];
                        let v = world[1] + ((i / n) as f32 / denom) * world[3];
                        let du = (u - 0.5) * cs - (v - 0.5) * sn;
                        let dv = (u - 0.5) * sn + (v - 0.5) * cs;
                        let r = du.hypot(dv) * 2.0;
                        let n1 = cpu_fbm3(u * 4.0 * sc, v * 4.0 * sc, sd);
                        let ridge = 1.0 - (n1 * 2.0 - 1.0).abs();
                        let raw = match kind {
                            GeoPrimitiveKind::MountainRange => (1.0 - r.clamp(0.0, 1.0)).powf(1.2) * (0.3 + ridge * 0.7),
                            GeoPrimitiveKind::Volcano => {
                                let cone = (1.0 - r.clamp(0.0, 1.0)).powf(1.5 + sharpness * 0.8);
                                let cald = smoothstep_cpu(0.18, 0.04, r) * 0.45;
                                (cone - cald).max(0.0)
                            }
                            GeoPrimitiveKind::Canyon => {
                                let meander = (dv * 5.0 * sc).sin() * 0.14 * asymmetry;
                                smoothstep_cpu(0.08, 0.34, (du - meander).abs())
                            }
                            GeoPrimitiveKind::Mesa => smoothstep_cpu(0.68, 0.42, r + (n1 - 0.5) * 0.18 * detail),
                            GeoPrimitiveKind::Island => smoothstep_cpu(0.95, 0.25, r + (n1 - 0.5) * 0.32),
                            GeoPrimitiveKind::SandDunes => (du * 12.0 * sc + n1 * 2.0).sin() * 0.5 + 0.5,
                            GeoPrimitiveKind::FaultEscarpment => smoothstep_cpu(-0.08, 0.14, du + (n1 - 0.5) * 0.15),
                            GeoPrimitiveKind::FoldedRidges => ((dv * 10.0 * sc + n1 * 1.8).sin() * 0.5 + 0.5).powf(1.0 + sharpness),
                            GeoPrimitiveKind::Badlands => ridge.powf(1.5) * (0.5 + 0.5 * (dv * 6.0 * sc).sin()),
                            GeoPrimitiveKind::GlacialValley => smoothstep_cpu(0.08, 0.42, du.abs()).powf(0.85) * 0.8 + ridge * 0.2,
                        };
                        (raw * *height).clamp(0.0, 1.5)
                    })
                    .collect();
                cache.insert((nid, 0), vals);
            }
            TerrainNode::Gradient { kind, angle, falloff, invert } => {
                let ang = angle.to_radians();
                let vals: Vec<f32> = (0..total)
                    .into_par_iter()
                    .map(|i| {
                        let u = world[0] + ((i % n) as f32 / denom) * world[2];
                        let v = world[1] + ((i / n) as f32 / denom) * world[3];
                        let d = (((u - 0.5) * 2.0).hypot((v - 0.5) * 2.0)).clamp(0.0, 1.0);
                        let raw = match kind {
                            GradientKind::Linear => ((u - 0.5) * ang.cos() + (v - 0.5) * ang.sin() + 0.5).clamp(0.0, 1.0),
                            _ => (1.0 - d).powf(falloff.max(0.1)).clamp(0.0, 1.0),
                        };
                        if *invert { 1.0 - raw } else { raw }
                    })
                    .collect();
                cache.insert((nid, 0), vals);
            }
            TerrainNode::Combine { mode, ratio, smoothness } => {
                let a = get_in(0, &cache).unwrap_or_else(|| vec![0.0; total]);
                let b = get_in(1, &cache).unwrap_or_else(|| vec![0.0; total]);
                let m = get_in(2, &cache);
                cache.insert(
                    (nid, 0),
                    cpu_combine_with_smoothness(&a, &b, m.as_deref(), *mode, *ratio, *smoothness),
                );
            }
            TerrainNode::Warp {
                strength,
                frequency,
                octaves: _,
                seed,
                passes,
                direction_deg,
                directional_bias,
                curl_mode: _,
            } => {
                let src = get_in(0, &cache).unwrap_or_else(|| vec![0.0; total]);
                let warp_f = get_in(1, &cache);
                let mask = get_in(2, &cache);
                let sd = derive_node_seed_u32(doc.world_seed, 0, 0, *seed);
                let dir = direction_deg.to_radians();
                let (dx_b, dy_b) = (dir.cos() * *directional_bias, dir.sin() * *directional_bias);
                let pass_cnt = (*passes).clamp(1, 8);
                let mut cur = src.clone();
                for p_i in 0..pass_cnt {
                    let ps = sd.wrapping_add(p_i * 97);
                    let next: Vec<f32> = (0..total)
                        .into_par_iter()
                        .map(|i| {
                            let x = i % n;
                            let y = i / n;
                            let u = x as f32 / denom;
                            let v = y as f32 / denom;
                            let m = mask.as_ref().map(|mv| mv[i].clamp(0.0, 1.0)).unwrap_or(1.0);
                            let str_eff = *strength * m * 0.25;
                            let (ox, oy) = if let Some(wf) = warp_f.as_ref() {
                                let wv = wf[i] - 0.5;
                                (wv * str_eff + dx_b * str_eff, wv * str_eff + dy_b * str_eff)
                            } else {
                                let nx = cpu_fbm3(u * *frequency, v * *frequency, ps) - 0.5;
                                let ny = cpu_fbm3(u * *frequency + 4.3, v * *frequency + 1.9, ps ^ 0x3b15) - 0.5;
                                ((nx + dx_b) * str_eff, (ny + dy_b) * str_eff)
                            };
                            cpu_sample_bilinear(&cur, n, u + ox, v + oy)
                        })
                        .collect();
                    cur = next;
                }
                cache.insert((nid, 0), cur);
            }
            TerrainNode::EdgeFalloff {
                shape,
                width,
                power,
                seed,
            } => {
                let src = get_in(0, &cache).unwrap_or_else(|| vec![0.0; total]);
                let sd = derive_node_seed_u32(doc.world_seed, 0, 0, *seed);
                let w = width.clamp(0.02, 0.5);
                let out: Vec<f32> = (0..total)
                    .into_par_iter()
                    .map(|i| {
                        let u = (i % n) as f32 / denom;
                        let v = (i / n) as f32 / denom;
                        let dx = (u - 0.5).abs() * 2.0;
                        let dy = (v - 0.5).abs() * 2.0;
                        let d = match shape {
                            FalloffShape::Radial => dx.hypot(dy),
                            FalloffShape::Box => dx.max(dy),
                            FalloffShape::Superellipse => (dx.powf(4.0) + dy.powf(4.0)).powf(0.25),
                            FalloffShape::NoiseWarped => dx.hypot(dy) + (cpu_fbm3(u * 6.0, v * 6.0, sd) - 0.5) * 0.25,
                        };
                        let env = smoothstep_cpu(1.0, (1.0 - w * 2.0).max(0.0), d).powf(power.max(0.1));
                        src[i] * env
                    })
                    .collect();
                cache.insert((nid, 0), out);
            }
            TerrainNode::Terrace { steps, sharpness, uniformity: _ } => {
                let src = get_in(0, &cache).unwrap_or_else(|| vec![0.0; total]);
                let mask = get_in(1, &cache);
                let s = (*steps).max(2) as f32;
                let sh = sharpness.clamp(0.0, 1.0);
                let out: Vec<f32> = (0..total)
                    .into_par_iter()
                    .map(|i| {
                        let v = src[i];
                        let m = mask.as_ref().map(|mv| mv[i].clamp(0.0, 1.0)).unwrap_or(1.0);
                        let sc = v.max(0.0) * s;
                        let f = sc - sc.floor();
                        let stepped = (sc.floor() + f.powf(1.0 + sh * 4.0)) / s;
                        v + (stepped - v) * (sh * m)
                    })
                    .collect();
                cache.insert((nid, 0), out);
            }
            TerrainNode::Transform {
                scale,
                rotation_deg,
                offset,
                tile_mode,
                clamp_edges,
                flip_x,
                flip_y,
                ..
            } => {
                let src = get_in(0, &cache).unwrap_or_else(|| vec![0.0; total]);
                let sc = scale.max(0.05);
                let rot = rotation_deg.to_radians();
                let (cs, sn) = (rot.cos(), rot.sin());
                let out: Vec<f32> = (0..total)
                    .into_par_iter()
                    .map(|i| {
                        let mut u = (i % n) as f32 / denom;
                        let mut v = (i / n) as f32 / denom;
                        if *flip_x { u = 1.0 - u; }
                        if *flip_y { v = 1.0 - v; }
                        let du = (u - 0.5) / sc;
                        let dv = (v - 0.5) / sc;
                        let mut su = du * cs - dv * sn + 0.5 - offset[0];
                        let mut sv = du * sn + dv * cs + 0.5 - offset[1];
                        if *tile_mode {
                            su = su.rem_euclid(1.0);
                            sv = sv.rem_euclid(1.0);
                        } else if !*clamp_edges
                            && (!(0.0..=1.0).contains(&su) || !(0.0..=1.0).contains(&sv))
                        {
                            return 0.0;
                        }
                        cpu_sample_bilinear(&src, n, su, sv)
                    })
                    .collect();
                cache.insert((nid, 0), out);
            }
            TerrainNode::Clamp { min, max, invert, .. } => {
                let a = get_in(0, &cache).unwrap_or_else(|| vec![0.0; total]);
                let res_v: Vec<f32> = a
                    .par_iter()
                    .map(|&v| {
                        let c = v.clamp(*min, *max);
                        if *invert { 1.0 - c } else { c }
                    })
                    .collect();
                cache.insert((nid, 0), res_v);
            }
            TerrainNode::Blur { radius, iterations } => {
                let a = get_in(0, &cache).unwrap_or_else(|| vec![0.0; total]);
                cache.insert((nid, 0), cpu_gaussian_blur(&a, n, *radius, *iterations));
            }
            TerrainNode::Fracture {
                scale,
                depth,
                crack_width,
                sharpness,
                warp_strength,
                block_tilt,
                slope_bias,
                seed,
            } => {
                let src = get_in(0, &cache).unwrap_or_else(|| vec![0.0; total]);
                let mask_in = get_in(1, &cache);
                let sd = derive_node_seed_u32(doc.world_seed, 0, 0, *seed);
                let cw = crack_width.max(0.005);
                let sharp_c = sharpness.clamp(0.0, 1.0);
                let pairs: Vec<(f32, f32)> = (0..total)
                    .into_par_iter()
                    .map(|i| {
                        let x = i % n;
                        let y = i / n;
                        let u = world[0] + (x as f32 / denom) * world[2];
                        let v = world[1] + (y as f32 / denom) * world[3];
                        let m = mask_in.as_ref().map(|mv| mv[i].clamp(0.0, 1.0)).unwrap_or(1.0);
                        let wx = (cpu_fbm3(u * 3.5, v * 3.5, sd ^ 0x517c_c1b7u32) - 0.5) * 0.22 * *warp_strength;
                        let wy = (cpu_fbm3(u * 3.5 + 4.1, v * 3.5 + 2.7, sd ^ 0x2c1b_3c6du32) - 0.5) * 0.22 * *warp_strength;
                        let px = (u + wx) * scale.max(1.0);
                        let py = (v + wy) * scale.max(1.0);
                        let (d1, d2, cell1) = cpu_voronoi2d(px, py, 0.86, DistanceMetric::Euclidean, sd);
                        let (e1, e2, _) = cpu_voronoi2d(px * 2.3 + 7.3, py * 2.3 + 1.9, 0.86, DistanceMetric::Euclidean, sd ^ 0x63d8_3595u32);
                        let c1 = 1.0 - smoothstep_cpu(0.0, cw, (d2 - d1).max(0.0));
                        let c2 = 1.0 - smoothstep_cpu(0.0, cw * 0.8, (e2 - e1).max(0.0));
                        let c_shaped = c1.max(c2 * 0.38).clamp(0.0, 1.0).powf(0.75 + sharp_c * 1.45);
                        let xl = x.saturating_sub(1);
                        let xr = (x + 1).min(n - 1);
                        let yu = y.saturating_sub(1);
                        let yd = (y + 1).min(n - 1);
                        let hx = 0.5 * (src[y * n + xr] - src[y * n + xl]);
                        let hy = 0.5 * (src[yd * n + x] - src[yu * n + x]);
                        let grad = hx.hypot(hy) * 0.325 * denom;
                        let slope_w = 1.0 + (smoothstep_cpu(0.05, 0.55, grad) - 1.0) * slope_bias.clamp(0.0, 1.0);
                        let block_shift = (cell1 - 0.5) * *depth * 0.72 * block_tilt.clamp(0.0, 1.0);
                        let h_out = (src[i] + (-c_shaped * *depth + block_shift) * (m * slope_w)).clamp(-1.0, 2.0);
                        (h_out, (c_shaped * m).clamp(0.0, 1.0))
                    })
                    .collect();
                let mut out_h = Vec::with_capacity(total);
                let mut out_m = Vec::with_capacity(total);
                for (h, m) in pairs {
                    out_h.push(h);
                    out_m.push(m);
                }
                cache.insert((nid, 0), out_h);
                cache.insert((nid, 1), out_m);
            }
            TerrainNode::Fault {
                angle_deg,
                offset,
                throw,
                shear,
                width,
                curve_amp,
                curve_freq,
                count,
                seed,
            } => {
                let src = get_in(0, &cache).unwrap_or_else(|| vec![0.0; total]);
                let mask_in = get_in(1, &cache);
                let sd = derive_node_seed_u32(doc.world_seed, 0, 0, *seed);
                let ang = angle_deg.to_radians();
                let (sx, sy) = (ang.cos(), ang.sin());
                let (px, py) = (-sy, sx);
                let cnt = (*count).clamp(1, 6);
                let w = width.max(0.004);
                let cf = curve_freq.max(0.25);
                let pairs: Vec<(f32, f32)> = (0..total)
                    .into_par_iter()
                    .map(|i| {
                        let x = i % n;
                        let y = i / n;
                        let u = world[0] + (x as f32 / denom) * world[2];
                        let v = world[1] + (y as f32 / denom) * world[3];
                        let mut su = x as f32 / denom;
                        let mut sv = y as f32 / denom;
                        let m = mask_in.as_ref().map(|mv| mv[i].clamp(0.0, 1.0)).unwrap_or(1.0);
                        let mut throw_sum = 0.0f32;
                        let mut line_m = 0.0f32;
                        let weight = 1.0 / (cnt as f32).sqrt();
                        for fi in 0..cnt {
                            let f_sd = sd ^ fi.wrapping_mul(0x9e37_79b9u32);
                            let spread = if cnt > 1 {
                                (fi as f32 / (cnt - 1) as f32 - 0.5) * 0.62
                            } else {
                                0.0
                            };
                            let rx = u - 0.5;
                            let ry = v - 0.5;
                            let along = rx * sx + ry * sy;
                            let across = rx * px + ry * py - *offset - spread;
                            let meander = (cpu_fbm3(along * cf + 3.1, fi as f32 * 1.7, f_sd) - 0.5) * 2.0 * *curve_amp;
                            let dist = across - meander;
                            let st = smoothstep_cpu(-w, w, dist);
                            let scarp = (-(dist * dist) / (w * w * 1.2).max(1e-5)).exp();
                            su += sx * ((st - 0.5) * *shear * weight * m);
                            sv += sy * ((st - 0.5) * *shear * weight * m);
                            throw_sum += (st - 0.5) * *throw * weight;
                            line_m = line_m.max(scarp);
                        }
                        let sh = cpu_sample_bilinear(&src, n, su, sv);
                        let h_base = src[i] + (sh - src[i]) * m;
                        ((h_base + throw_sum * m).clamp(-1.0, 2.0), (line_m * m).clamp(0.0, 1.0))
                    })
                    .collect();
                let mut out_h = Vec::with_capacity(total);
                let mut out_m = Vec::with_capacity(total);
                for (h, m) in pairs {
                    out_h.push(h);
                    out_m.push(m);
                }
                cache.insert((nid, 0), out_h);
                cache.insert((nid, 1), out_m);
            }
            TerrainNode::Transpose {
                detail_radius,
                strength,
                slope_adapt,
                volume_preserve,
                clamp_detail,
            } => {
                let target = get_in(0, &cache).unwrap_or_else(|| vec![0.0; total]);
                let detail = get_in(1, &cache).unwrap_or_else(|| target.clone());
                let mask_in = get_in(2, &cache);
                let low = cpu_gaussian_blur(&detail, n, detail_radius.clamp(1.0, 12.0), 2);
                let cd = clamp_detail.max(0.01);
                let pairs: Vec<(f32, f32)> = (0..total)
                    .into_par_iter()
                    .map(|i| {
                        let x = i % n;
                        let y = i / n;
                        let m = mask_in.as_ref().map(|mv| mv[i].clamp(0.0, 1.0)).unwrap_or(1.0);
                        let hi = (detail[i] - low[i]).clamp(-cd, cd);
                        let xl = x.saturating_sub(1);
                        let xr = (x + 1).min(n - 1);
                        let yu = y.saturating_sub(1);
                        let yd = (y + 1).min(n - 1);
                        let hx = 0.5 * (target[y * n + xr] - target[y * n + xl]);
                        let hy = 0.5 * (target[yd * n + x] - target[yu * n + x]);
                        let grad = hx.hypot(hy) * 0.325 * denom;
                        let slope_w = 1.0 - smoothstep_cpu(0.18, 0.85, grad) * 0.65 * slope_adapt.clamp(0.0, 1.0);
                        let flat_atten = 1.0 + (smoothstep_cpu(0.01, 0.22, grad) - 1.0) * (volume_preserve.clamp(0.0, 1.0) * 0.35);
                        let delta = (hi * *strength * slope_w * flat_atten).clamp(-cd, cd);
                        ((target[i] + delta * m).clamp(-1.0, 2.0), (0.5 + hi / (2.0 * cd)).clamp(0.0, 1.0))
                    })
                    .collect();
                let mut out_h = Vec::with_capacity(total);
                let mut out_m = Vec::with_capacity(total);
                for (h, d) in pairs {
                    out_h.push(h);
                    out_m.push(d);
                }
                cache.insert((nid, 0), out_h);
                cache.insert((nid, 1), out_m);
            }
            TerrainNode::SlopeMask {
                min_angle,
                max_angle,
                falloff,
                height_scale,
            } => {
                let src = get_in(0, &cache).unwrap_or_else(|| vec![0.0; total]);
                let f = falloff.max(0.5);
                let out: Vec<f32> = (0..total)
                    .into_par_iter()
                    .map(|i| {
                        let x = i % n;
                        let y = i / n;
                        let hx = (src[y * n + (x + 1).min(n - 1)] - src[y * n + x.saturating_sub(1)]) * 0.5 * *height_scale * denom;
                        let hy = (src[(y + 1).min(n - 1) * n + x] - src[y.saturating_sub(1) * n + x]) * 0.5 * *height_scale * denom;
                        let deg = hx.hypot(hy).atan().to_degrees();
                        smoothstep_cpu(*min_angle - f, *min_angle + f, deg)
                            * (1.0 - smoothstep_cpu(*max_angle - f, *max_angle + f, deg))
                    })
                    .collect();
                cache.insert((nid, 0), out);
            }
            TerrainNode::HeightMask {
                min_height,
                max_height,
                falloff,
            } => {
                let src = get_in(0, &cache).unwrap_or_else(|| vec![0.0; total]);
                let f = falloff.max(0.005);
                let out: Vec<f32> = src
                    .par_iter()
                    .map(|&h| {
                        smoothstep_cpu(*min_height - f, *min_height + f, h)
                            * (1.0 - smoothstep_cpu(*max_height - f, *max_height + f, h))
                    })
                    .collect();
                cache.insert((nid, 0), out);
            }
            TerrainNode::CurvatureMask { mode, strength, radius } => {
                let src = get_in(0, &cache).unwrap_or_else(|| vec![0.0; total]);
                let r = (radius.round() as isize).clamp(1, 8);
                let out: Vec<f32> = (0..total)
                    .into_par_iter()
                    .map(|i| {
                        let x = (i % n) as isize;
                        let y = (i / n) as isize;
                        let s = |ix: isize, iy: isize| {
                            src[iy.clamp(0, n as isize - 1) as usize * n + ix.clamp(0, n as isize - 1) as usize]
                        };
                        let lap = (s(x + r, y) + s(x - r, y) + s(x, y + r) + s(x, y - r)) * 0.25 - src[i];
                        let k = lap * *strength * 8.0;
                        match mode {
                            CurvatureMode::Convex => (-k).clamp(0.0, 1.0),
                            CurvatureMode::Concave => k.clamp(0.0, 1.0),
                            _ => (k * 0.5 + 0.5).clamp(0.0, 1.0),
                        }
                    })
                    .collect();
                cache.insert((nid, 0), out);
            }
            TerrainNode::CavityMask { radius, strength, bias } => {
                let src = get_in(0, &cache).unwrap_or_else(|| vec![0.0; total]);
                let r = (radius.round() as isize).clamp(1, 8);
                let out: Vec<f32> = (0..total)
                    .into_par_iter()
                    .map(|i| {
                        let x = (i % n) as isize;
                        let y = (i / n) as isize;
                        let s = |ix: isize, iy: isize| {
                            src[iy.clamp(0, n as isize - 1) as usize * n + ix.clamp(0, n as isize - 1) as usize]
                        };
                        let avg = (s(x + r, y) + s(x - r, y) + s(x, y + r) + s(x, y - r)) * 0.25;
                        ((avg - src[i]) * *strength * 12.0 + *bias).clamp(0.0, 1.0)
                    })
                    .collect();
                cache.insert((nid, 0), out);
            }
            TerrainNode::RoughnessMask { radius, gain, .. } => {
                let src = get_in(0, &cache).unwrap_or_else(|| vec![0.0; total]);
                let r = (radius.round() as isize).clamp(1, 6);
                let out: Vec<f32> = (0..total)
                    .into_par_iter()
                    .map(|i| {
                        let x = (i % n) as isize;
                        let y = (i / n) as isize;
                        let mut sum = 0.0f32;
                        let mut sum2 = 0.0f32;
                        let mut cnt = 0.0f32;
                        for dy in -r..=r {
                            let sy = (y + dy).clamp(0, n as isize - 1) as usize;
                            for dx in -r..=r {
                                let sx = (x + dx).clamp(0, n as isize - 1) as usize;
                                let v = src[sy * n + sx];
                                sum += v;
                                sum2 += v * v;
                                cnt += 1.0;
                            }
                        }
                        let mean = sum / cnt;
                        ((sum2 / cnt - mean * mean).max(0.0).sqrt() * *gain * 10.0).clamp(0.0, 1.0)
                    })
                    .collect();
                cache.insert((nid, 0), out);
            }
            TerrainNode::AspectMask {
                azimuth_deg,
                spread_deg,
                min_slope_deg,
                height_scale,
            } => {
                let src = get_in(0, &cache).unwrap_or_else(|| vec![0.0; total]);
                let target_rad = azimuth_deg.to_radians();
                let (tx, ty) = (target_rad.cos(), target_rad.sin());
                let half_spread = spread_deg.to_radians().max(0.05);
                let out: Vec<f32> = (0..total)
                    .into_par_iter()
                    .map(|i| {
                        let x = i % n;
                        let y = i / n;
                        let hx = (src[y * n + (x + 1).min(n - 1)] - src[y * n + x.saturating_sub(1)]) * 0.5 * *height_scale * denom;
                        let hy = (src[(y + 1).min(n - 1) * n + x] - src[y.saturating_sub(1) * n + x]) * 0.5 * *height_scale * denom;
                        let gl = hx.hypot(hy);
                        let deg = gl.atan().to_degrees();
                        if deg < *min_slope_deg || gl < 1e-5 {
                            0.0
                        } else {
                            let dot = ((-hx * tx) + (-hy * ty)) / gl;
                            let ang_diff = dot.clamp(-1.0, 1.0).acos();
                            (1.0 - ang_diff / half_spread).clamp(0.0, 1.0)
                        }
                    })
                    .collect();
                cache.insert((nid, 0), out);
            }
            TerrainNode::Reroute { .. } => {
                if let Some(v) = get_in(0, &cache) {
                    cache.insert((nid, 0), v);
                }
            }
            TerrainNode::PortalOut { name, .. } => {
                let v = get_in(0, &cache).unwrap_or_else(|| vec![0.0; total]);
                portals.insert(name.clone(), v.clone());
                cache.insert((nid, 0), v);
            }
            TerrainNode::PortalIn { name, .. } => {
                let v = portals
                    .get(name)
                    .cloned()
                    .unwrap_or_else(|| vec![0.0; total]);
                cache.insert((nid, 0), v);
            }
            TerrainNode::Group { def_json, outputs, .. } => {
                if depth < 8 {
                    if let Ok(def) = serde_json::from_str::<MacroDef>(def_json) {
                        let ext_ins: Vec<(egui_snarl::NodeId, usize, Vec<f32>)> = def
                            .inputs
                            .iter()
                            .enumerate()
                            .filter_map(|(i, b)| {
                                get_in(i, &cache).map(|v| (b.target_node, b.target_input, v))
                            })
                            .collect();
                        for (out_idx, obind) in def.outputs.iter().enumerate() {
                            if let Ok(res) = cpu_eval_snarl(
                                doc,
                                &def.snarl,
                                resolution,
                                world,
                                &ext_ins,
                                Some((obind.source_node, obind.source_output)),
                                depth + 1,
                            ) {
                                cache.insert((nid, out_idx), res);
                            }
                        }
                        if outputs.is_empty() && !cache.contains_key(&(nid, 0)) {
                            if let Some(v) = get_in(0, &cache) {
                                cache.insert((nid, 0), v);
                            }
                        }
                    }
                }
            }
            TerrainNode::ThermalErosion { iterations, talus_angle, strength, .. } => {
                let a = get_in(0, &cache).unwrap_or_else(|| vec![0.0; total]);
                cache.insert((nid, 0), cpu_thermal_erosion(&a, n, *iterations, *talus_angle, *strength));
            }
            TerrainNode::StreamPowerErosion {
                iterations,
                erodibility,
                uplift,
                area_exponent,
                slope_exponent,
                talus_angle,
                strata_strength,
                strata_freq,
                alluvial_fill,
            } => {
                let a = get_in(0, &cache).unwrap_or_else(|| vec![0.0; total]);
                let r_m = get_in(1, &cache);
                let h_m = get_in(2, &cache);
                let out = crate::engine::stream_power::simulate_stream_power(
                    &a,
                    r_m.as_deref(),
                    h_m.as_deref(),
                    n,
                    crate::engine::stream_power::StreamPowerParams {
                        iterations: *iterations,
                        erodibility: *erodibility,
                        uplift: *uplift,
                        area_exponent: *area_exponent,
                        slope_exponent: *slope_exponent,
                        talus_angle: *talus_angle,
                        strata_strength: *strata_strength,
                        strata_freq: *strata_freq,
                        alluvial_fill: *alluvial_fill,
                    },
                    None,
                );
                cache.insert((nid, 0), out.height);
                cache.insert((nid, 1), out.drainage);
                cache.insert((nid, 2), out.wear);
                cache.insert((nid, 3), out.deposition);
            }
            TerrainNode::CoastalErosion {
                water_level,
                wave_strength,
                cliff_height,
                beach_width,
                shelf_depth,
                erosion_passes,
            } => {
                let a = get_in(0, &cache).unwrap_or_else(|| vec![0.0; total]);
                let m = get_in(1, &cache);
                let out = crate::engine::coastal_erosion::simulate_coastal_erosion(
                    &a,
                    m.as_deref(),
                    n,
                    crate::engine::coastal_erosion::CoastalParams {
                        water_level: *water_level,
                        wave_strength: *wave_strength,
                        cliff_height: *cliff_height,
                        beach_width: *beach_width,
                        shelf_depth: *shelf_depth,
                        erosion_passes: *erosion_passes,
                    },
                );
                cache.insert((nid, 0), out.height);
                cache.insert((nid, 1), out.beach_mask);
                cache.insert((nid, 2), out.sea_cliff_mask);
                cache.insert((nid, 3), out.shoal_mask);
            }
            TerrainNode::HydraulicErosion {
                iterations,
                sediment_capacity,
                erosion_rate,
                downcutting,
                strata_strength,
                strata_freq,
                ..
            } => {
                let a = get_in(0, &cache).unwrap_or_else(|| vec![0.0; total]);
                let r_m = get_in(1, &cache);
                let h_m = get_in(2, &cache);
                let out = crate::engine::stream_power::simulate_stream_power(
                    &a,
                    r_m.as_deref(),
                    h_m.as_deref(),
                    n,
                    crate::engine::stream_power::StreamPowerParams {
                        iterations: (*iterations / 4).clamp(4, 24),
                        erodibility: (*erosion_rate * *downcutting * 1.4).clamp(0.1, 3.0),
                        uplift: 0.0,
                        area_exponent: 0.5,
                        slope_exponent: 1.0,
                        talus_angle: 36.0,
                        strata_strength: *strata_strength,
                        strata_freq: *strata_freq,
                        alluvial_fill: (sediment_capacity / 10.0).clamp(0.1, 0.7),
                    },
                    None,
                );
                cache.insert((nid, 0), out.height);
                cache.insert((nid, 1), out.drainage);
                cache.insert((nid, 2), out.wear);
                cache.insert((nid, 3), out.deposition);
            }
            TerrainNode::DropletErosion {
                droplets,
                inertia,
                sediment_capacity,
                min_slope,
                erode_speed,
                deposit_speed,
                evaporate_speed,
                gravity,
                max_steps,
                radius,
                seed,
            } => {
                let a = get_in(0, &cache).unwrap_or_else(|| vec![0.0; total]);
                let r_m = get_in(1, &cache);
                let out = simulate_droplet_erosion(
                    &a,
                    r_m.as_deref(),
                    n,
                    DropletParams {
                        droplets: *droplets,
                        inertia: *inertia,
                        sediment_capacity: *sediment_capacity,
                        min_slope: *min_slope,
                        erode_speed: *erode_speed,
                        deposit_speed: *deposit_speed,
                        evaporate_speed: *evaporate_speed,
                        gravity: *gravity,
                        max_steps: *max_steps,
                        radius: *radius,
                        seed: *seed as u64,
                    },
                    None,
                );
                cache.insert((nid, 0), out.height);
                cache.insert((nid, 1), out.flow);
            }
            TerrainNode::RiversLakes {
                river_threshold,
                carve_depth,
                carve_width,
                lake_min_depth,
                max_lake_depth,
                routing,
                fill_pits,
            } => {
                let a = get_in(0, &cache).unwrap_or_else(|| vec![0.0; total]);
                let out = solve_hydrology(
                    &a,
                    resolution,
                    *river_threshold,
                    *carve_depth,
                    *carve_width,
                    *lake_min_depth,
                    *max_lake_depth,
                    *routing,
                    *fill_pits,
                );
                cache.insert((nid, 0), out.carved_heights);
                cache.insert((nid, 1), out.river_mask);
            }
            TerrainNode::Spline {
                kind,
                points,
                width,
                falloff,
                depth,
                smoothness,
                curve_mode,
                closed,
                max_grade_deg,
                banking_deg,
                bank_slope,
                floodplain_width,
                shoulder_noise,
                point_attrs,
            } => {
                let a = get_in(0, &cache);
                let out = evaluate_spline_node(
                    a.as_deref(),
                    resolution,
                    *kind,
                    *curve_mode,
                    *closed,
                    points,
                    point_attrs,
                    *width,
                    *falloff,
                    *depth,
                    *smoothness,
                    *max_grade_deg,
                    *banking_deg,
                    *bank_slope,
                    *floodplain_width,
                    *shoulder_noise,
                    &doc.world_bounds,
                );
                cache.insert((nid, 0), out.height);
                cache.insert((nid, 1), out.mask);
            }
            TerrainNode::PoiZone {
                shape_radial,
                center,
                radius,
                vertices,
                blend_mode,
                target_height,
                falloff,
                noise_breakup,
                seed,
            } => {
                let a = get_in(0, &cache);
                let (h, m, d) = evaluate_poi_zone(
                    a.as_deref(),
                    n,
                    *shape_radial,
                    *center,
                    *radius,
                    vertices,
                    *blend_mode,
                    *target_height,
                    *falloff,
                    *noise_breakup,
                    *seed,
                );
                cache.insert((nid, 0), h);
                cache.insert((nid, 1), m);
                cache.insert((nid, 2), d);
            }
            TerrainNode::Stratify {
                layers,
                strength,
                sharpness,
                tilt_deg,
                tilt_azimuth,
                warp_strength,
                warp_scale,
                thickness_variation,
                slope_bias,
                seed,
            } => {
                let src = get_in(0, &cache).unwrap_or_else(|| vec![0.0; total]);
                let mask_in = get_in(1, &cache);
                let layers_u = (*layers).clamp(3, 48);
                let layers_f = layers_u as f32;
                let seed_u = derive_node_seed_u32(doc.world_seed, 0, 0, *seed);
                let str_c = strength.clamp(0.0, 1.0);
                let sharp_c = sharpness.clamp(0.0, 1.0);
                let az = tilt_azimuth.to_radians();
                let dir_x = az.cos();
                let dir_y = az.sin();
                let dip = tilt_deg.clamp(-45.0, 45.0).to_radians().tan() * 0.35;
                let w_str = warp_strength.clamp(0.0, 1.0);
                let w_scale = warp_scale.max(0.25);
                let tv = thickness_variation.clamp(0.0, 1.0) * 0.65;
                let s_bias = slope_bias.clamp(0.0, 1.0);
                let ph1 = (hash_u32(seed_u ^ 0x9e37_79b9u32) & 0xffff) as f32 * 0.0001;
                let ph2 = (hash_u32(seed_u ^ 0x85eb_ca6bu32) & 0xffff) as f32 * 0.0001;
                let denom = (n.saturating_sub(1)).max(1) as f32;
                let smoothstep = |e0: f32, e1: f32, x: f32| -> f32 {
                    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
                    t * t * (3.0 - 2.0 * t)
                };
                let fbm3 = |px: f32, py: f32, sd: u32| -> f32 {
                    let mut sum = 0.0f32;
                    let mut amp = 0.5f32;
                    let mut freq = 1.0f32;
                    let mut norm = 0.0f32;
                    for i in 0..3u32 {
                        sum += cpu_perlin2d(px * freq, py * freq, sd.wrapping_add(i * 37)) * amp;
                        norm += amp;
                        amp *= 0.5;
                        freq *= 2.0;
                    }
                    sum / norm.max(1e-5)
                };
                let sample = |ix: isize, iy: isize| -> f32 {
                    let cx = ix.clamp(0, n as isize - 1) as usize;
                    let cy = iy.clamp(0, n as isize - 1) as usize;
                    src[cy * n + cx]
                };
                let mut out_h = vec![0.0f32; total];
                let mut out_m = vec![0.0f32; total];
                for y in 0..n {
                    for x in 0..n {
                        let idx = y * n + x;
                        let h = src[idx];
                        let m = mask_in
                            .as_ref()
                            .map(|mv| mv[idx].clamp(0.0, 1.0))
                            .unwrap_or(1.0);
                        let u = world[0] + (x as f32 / denom) * world[2];
                        let v = world[1] + (y as f32 / denom) * world[3];
                        let tilt_off = ((u - 0.5) * dir_x + (v - 0.5) * dir_y) * dip;
                        let fold =
                            (fbm3(u * w_scale, v * w_scale, seed_u) - 0.5) * 0.32 * w_str;
                        let base_s = (h + tilt_off + fold) * layers_f;
                        let s = base_s
                            + tv * (0.28 * (base_s * 1.618034 + ph1).sin()
                                + 0.16 * (base_s * 2.718282 + ph2).sin());
                        let layer_i = s.floor() as i32;
                        let frac = s - s.floor();
                        let lh = (hash_u32((layer_i as u32) ^ seed_u.wrapping_mul(2_654_435_761))
                            & 0x00ff_ffff) as f32
                            / (0x0100_0000u32 as f32);
                        let p = 1.0 + sharp_c * (3.2 + 3.0 * lh);
                        let sm = smoothstep(0.0, 1.0, frac);
                        let shaped = frac + (sm.powf(p) - frac) * 0.85;
                        let ds = (shaped - frac) / layers_f;
                        let hx = 0.5 * (sample(x as isize + 1, y as isize) - sample(x as isize - 1, y as isize));
                        let hy = 0.5 * (sample(x as isize, y as isize + 1) - sample(x as isize, y as isize - 1));
                        let grad = (hx * hx + hy * hy).sqrt() * 0.325 * denom;
                        let slope_w = 1.0 + (smoothstep(0.06, 0.50, grad) - 1.0) * s_bias;
                        let eff = (str_c * m * slope_w).clamp(0.0, 1.0);
                        out_h[idx] = (h + ds * eff).clamp(-1.0, 2.0);
                        out_m[idx] = (lh * 0.78 + smoothstep(0.62, 0.98, frac) * 0.22).clamp(0.0, 1.0) * m;
                    }
                }
                cache.insert((nid, 0), out_h);
                cache.insert((nid, 1), out_m);
            }
            TerrainNode::Constant { value } => {
                cache.insert((nid, 0), vec![*value; total]);
            }
            TerrainNode::Compare { op, tolerance, gain } => {
                let a = get_in(0, &cache).unwrap_or_else(|| vec![0.0; total]);
                let b = get_in(1, &cache).unwrap_or_else(|| vec![0.0; total]);
                let tol = (*tolerance).max(1e-4);
                let out: Vec<f32> = (0..total)
                    .map(|i| {
                        let va = a[i];
                        let vb = b[i];
                        let v = match op {
                            CompareOp::DiffAbs => (va - vb).abs() * *gain,
                            CompareOp::DiffSigned => 0.5 + (va - vb) * *gain * 0.5,
                            CompareOp::GreaterThan => smoothstep(-tol, tol, va - vb),
                            CompareOp::LessThan => smoothstep(-tol, tol, vb - va),
                            CompareOp::Equal => 1.0 - smoothstep(0.0, tol, (va - vb).abs()),
                            CompareOp::Min => va.min(vb),
                            CompareOp::Max => va.max(vb),
                            CompareOp::Ratio => (va / vb.abs().max(1e-4)) * *gain * 0.25,
                        };
                        v.clamp(0.0, 1.0)
                    })
                    .collect();
                cache.insert((nid, 0), out);
            }
            TerrainNode::Shaper { mode, strength, exponent, midpoint } => {
                let src = get_in(0, &cache).unwrap_or_else(|| vec![0.0; total]);
                let mask = get_in(1, &cache);
                let exp_v = (*exponent).max(0.2);
                let mid = midpoint.clamp(0.05, 0.95);
                let out: Vec<f32> = (0..total)
                    .map(|i| {
                        let h = src[i];
                        let hc = h.clamp(0.0, 1.0);
                        let m = mask.as_ref().map(|mv| mv[i].clamp(0.0, 1.0)).unwrap_or(1.0);
                        let shaped = match mode {
                            ShaperMode::ConcavePeaks => hc.max(1e-5).powf(exp_v),
                            ShaperMode::ConvexDomes => 1.0 - (1.0 - hc).max(1e-5).powf(exp_v),
                            ShaperMode::ThermalProfile => {
                                if hc < mid {
                                    (hc / mid).max(1e-5).powf(0.72) * mid
                                } else {
                                    mid + (1.0 - ((1.0 - hc) / (1.0 - mid)).max(1e-5).powf(exp_v)) * (1.0 - mid)
                                }
                            }
                            ShaperMode::PlateauLift => {
                                let t = smoothstep(0.0, mid, hc);
                                (hc * 0.4 + ((0.85 + (hc - mid) * 0.25) - hc * 0.4) * t).clamp(0.0, 1.0)
                            }
                            ShaperMode::SCurve => {
                                let s = hc * hc * (3.0 - 2.0 * hc);
                                (hc * 0.15 + s * 0.85).max(1e-5).powf(1.0 + (exp_v * 0.75 - 1.0) * 0.5)
                            }
                        };
                        h + (shaped - h) * (strength.clamp(0.0, 1.0) * m)
                    })
                    .collect();
                cache.insert((nid, 0), out);
            }
            TerrainNode::MultiCombine {
                mode,
                ratio,
                smoothness,
                equal_weight,
            } => {
                let base = get_in(0, &cache).unwrap_or_else(|| vec![0.0; total]);
                let mut cur = base.clone();
                let mut k = 0usize;
                for i in 1..8usize {
                    if let Some(layer) = get_in(i, &cache) {
                        k += 1;
                        let (step_mode, step_ratio) =
                            if *equal_weight && matches!(mode, CombineMode::Average | CombineMode::Blend) {
                                let r = if matches!(mode, CombineMode::Average) {
                                    1.0 / (k as f32 + 1.0)
                                } else {
                                    (*ratio / (k as f32 + 1.0)).clamp(0.0, 1.0)
                                };
                                (CombineMode::Blend, r)
                            } else {
                                (*mode, *ratio)
                            };
                        cur = cpu_combine_with_smoothness(&cur, &layer, None, step_mode, step_ratio, *smoothness);
                    }
                }
                if let Some(mask) = get_in(8, &cache) {
                    cur = cpu_combine_with_smoothness(&base, &cur, Some(&mask), CombineMode::Blend, 1.0, *smoothness);
                }
                cache.insert((nid, 0), cur);
            }
            TerrainNode::Layers {
                mode1,
                opacity1,
                mode2,
                opacity2,
                mode3,
                opacity3,
                smoothness,
            } => {
                let mut cur = get_in(0, &cache).unwrap_or_else(|| vec![0.0; total]);
                for (li, mi, mode, op) in [
                    (1, 2, *mode1, *opacity1),
                    (3, 4, *mode2, *opacity2),
                    (5, 6, *mode3, *opacity3),
                ] {
                    if let Some(layer) = get_in(li, &cache) {
                        let m = get_in(mi, &cache);
                        cur = cpu_combine_with_smoothness(&cur, &layer, m.as_deref(), mode, op, *smoothness);
                    }
                }
                cache.insert((nid, 0), cur);
            }
            TerrainNode::Edge { threshold, width, mode, feather } => {
                let src = get_in(0, &cache).unwrap_or_else(|| vec![0.0; total]);
                let w_px = (*width).round().clamp(1.0, 12.0) as isize;
                let w2 = w_px * w_px;
                let f = (*feather).max(0.01);
                let mut out = vec![0.0f32; total];
                for y in 0..n {
                    for x in 0..n {
                        let c = if src[y * n + x] >= *threshold { 1.0f32 } else { 0.0f32 };
                        let (mut lo, mut hi) = (c, c);
                        for dy in -w_px..=w_px {
                            for dx in -w_px..=w_px {
                                if dx * dx + dy * dy <= w2 {
                                    let sx = (x as isize + dx).clamp(0, n as isize - 1) as usize;
                                    let sy = (y as isize + dy).clamp(0, n as isize - 1) as usize;
                                    let s = if src[sy * n + sx] >= *threshold { 1.0 } else { 0.0 };
                                    lo = lo.min(s);
                                    hi = hi.max(s);
                                }
                            }
                        }
                        let e = match mode {
                            EdgeMode::Both => hi - lo,
                            EdgeMode::Outer => (hi - c).max(0.0),
                            EdgeMode::Inner => (c - lo).max(0.0),
                        };
                        out[y * n + x] = smoothstep(0.0, f, e).clamp(0.0, 1.0);
                    }
                }
                cache.insert((nid, 0), out);
            }
            TerrainNode::TextureBase { slope_weight, curvature_weight, height_weight, contrast, .. } => {
                let src = get_in(0, &cache).unwrap_or_else(|| vec![0.0; total]);
                let sample = |ix: isize, iy: isize| -> f32 {
                    src[iy.clamp(0, n as isize - 1) as usize * n + ix.clamp(0, n as isize - 1) as usize]
                };
                let wsum = (*slope_weight + *curvature_weight + *height_weight).max(1e-4);
                let mut out = vec![0.0f32; total];
                for y in 0..n {
                    for x in 0..n {
                        let h = src[y * n + x].clamp(0.0, 1.0);
                        let dx = (sample(x as isize + 1, y as isize) - sample(x as isize - 1, y as isize)) * n as f32 * 0.5;
                        let dy = (sample(x as isize, y as isize + 1) - sample(x as isize, y as isize - 1)) * n as f32 * 0.5;
                        let slope_n = ((dx * dx + dy * dy).sqrt() / 2.2).clamp(0.0, 1.0);
                        let avg = (sample(x as isize - 1, y as isize) + sample(x as isize + 1, y as isize)
                                 + sample(x as isize, y as isize - 1) + sample(x as isize, y as isize + 1)) * 0.25;
                        let curv_n = ((h - avg) * n as f32 * 0.14 + 0.5).clamp(0.0, 1.0);
                        let v = ((h * *height_weight + slope_n * *slope_weight + curv_n * *curvature_weight) / wsum - 0.5) * *contrast + 0.5;
                        out[y * n + x] = v.clamp(0.0, 1.0);
                    }
                }
                cache.insert((nid, 0), out);
            }
            TerrainNode::Peaks { radius, prominence, sharpness, min_height, ridge_mix } => {
                let src = get_in(0, &cache).unwrap_or_else(|| vec![0.0; total]);
                let sample = |ix: isize, iy: isize| -> f32 {
                    src[iy.clamp(0, n as isize - 1) as usize * n + ix.clamp(0, n as isize - 1) as usize]
                };
                let r1 = (*radius).round().clamp(1.0, 16.0) as isize;
                let r2 = r1 * 2;
                let mut out = vec![0.0f32; total];
                for y in 0..n {
                    for x in 0..n {
                        let h0 = src[y * n + x];
                        let (mut m1, mut m2) = (0.0f32, 0.0f32);
                        for i in 0..8 {
                            let ang = i as f32 * 0.78539816;
                            let (ca, sa) = (ang.cos(), ang.sin());
                            m1 += sample(x as isize + (ca * r1 as f32).round() as isize, y as isize + (sa * r1 as f32).round() as isize);
                            m2 += sample(x as isize + (ca * r2 as f32).round() as isize, y as isize + (sa * r2 as f32).round() as isize);
                        }
                        let d1 = (h0 - m1 * 0.125).max(0.0) * n as f32 * 0.04 * *prominence;
                        let d2 = (h0 - m2 * 0.125).max(0.0) * n as f32 * 0.025 * *prominence;
                        let score = (d1.min(d2) * 1.4) * (1.0 - *ridge_mix) + ((d1 + d2) * 0.6) * *ridge_mix;
                        let gate = smoothstep(*min_height - 0.06, *min_height + 0.08, h0);
                        out[y * n + x] = (score.max(1e-5).powf((*sharpness).max(0.2)) * gate).clamp(0.0, 1.0);
                    }
                }
                cache.insert((nid, 0), out);
            }
            TerrainNode::ModifierOp { modifier, mix } => {
                let src = get_in(0, &cache).unwrap_or_else(|| vec![0.0; total]);
                let mut out = src.clone();
                crate::graph::modifiers::apply_inline_modifiers(
                    &mut out,
                    n,
                    std::slice::from_ref(modifier),
                );
                let m_val = mix.clamp(0.0, 1.0);
                if let Some(mask) = get_in(1, &cache) {
                    for i in 0..total {
                        let w = m_val * mask[i].clamp(0.0, 1.0);
                        out[i] = src[i] + (out[i] - src[i]) * w;
                    }
                } else if m_val < 0.9999 {
                    for i in 0..total {
                        out[i] = src[i] + (out[i] - src[i]) * m_val;
                    }
                }
                cache.insert((nid, 0), out);
            }
            _ => {
                // Fallback pass-through or neutral scalar on unsupported CPU nodes
                let fallback = get_in(0, &cache).unwrap_or_else(|| vec![0.25; total]);
                cache.insert((nid, 0), fallback);
            }
        }
    }
    if let Some((out_nid, out_slot)) = macro_output {
        return cache
            .remove(&(out_nid, out_slot))
            .ok_or_else(|| "Macro output node did not evaluate".to_string());
    }
    Err("No Output node found in graph".to_string())
}
