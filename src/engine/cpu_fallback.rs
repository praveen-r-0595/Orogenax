use rayon::prelude::*;

use crate::core::derive_node_seed_u32;
use crate::engine::droplet_erosion::{simulate_droplet_erosion, DropletParams};
use crate::engine::gameplay::{evaluate_poi_zone, evaluate_spline_node};
use crate::engine::hydrology::solve_hydrology;
use crate::graph::node::{CombineMode, GradientKind, TerrainNode};
use crate::graph::{upstream_in_snarl, GraphDoc};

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
    let h = hash2_u32(ix, iy, seed) & 7u32;
    let u = if h < 4 { fx } else { fy };
    let v = if h < 4 { fy } else { fx };
    let s1 = if (h & 1) != 0 { -u } else { u };
    let s2 = if (h & 2) != 0 { -v } else { v };
    s1 + s2
}

#[inline]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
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
    (nx0 + (nx1 - nx0) * v).mul_add(0.5, 0.5).clamp(0.0, 1.0)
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
                let mut freq = 1.0f32;
                let mut norm = 0.0f32;
                for i in 0..oct {
                    sum += cpu_perlin2d(px0 * freq, py0 * freq, seed.wrapping_add(i * 37)) * amp;
                    norm += amp;
                    amp *= persistence;
                    freq *= lacunarity;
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

pub fn cpu_combine(a: &[f32], b: &[f32], mask: Option<&[f32]>, mode: CombineMode, ratio: f32) -> Vec<f32> {
    (0..a.len())
        .into_par_iter()
        .map(|i| {
            let va = a[i];
            let vb = b.get(i).copied().unwrap_or(0.0);
            let t = (ratio * mask.and_then(|m| m.get(i).copied()).unwrap_or(1.0)).clamp(0.0, 1.0);
            match mode {
                CombineMode::Add => va + vb * t,
                CombineMode::Subtract => va - vb * t,
                CombineMode::Multiply => va * (1.0 + (vb - 1.0) * t),
                CombineMode::Max => va.max(vb * t),
                CombineMode::Min => va.min(vb),
                CombineMode::Average | CombineMode::Blend => va + (vb - va) * t,
                _ => va + (vb - va) * t,
            }
        })
        .collect()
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
    let n = resolution as usize;
    let total = n * n;
    let Some(snarl) = doc.snarl_at(doc.active_sheet) else {
        return Err("Missing active graph sheet".into());
    };
    let world = doc.world_bounds.uniform_world(resolution, resolution);
    let order = crate::graph::topo_order(snarl);
    let mut cache: std::collections::HashMap<(egui_snarl::NodeId, usize), Vec<f32>> =
        std::collections::HashMap::new();

    for nid in order {
        let Some(node) = snarl.get_node(nid) else {
            continue;
        };
        let get_in = |idx: usize, cache: &std::collections::HashMap<(egui_snarl::NodeId, usize), Vec<f32>>| {
            upstream_in_snarl(snarl, nid, idx)
                .and_then(|out_pin| cache.get(&(out_pin.node, out_pin.output)))
                .cloned()
        };
        if matches!(node, TerrainNode::Output) {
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
            TerrainNode::Gradient { kind, angle, falloff, invert } => {
                let ang = angle.to_radians();
                let denom = (n.saturating_sub(1)).max(1) as f32;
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
            TerrainNode::Combine { mode, ratio, .. } => {
                let a = get_in(0, &cache).unwrap_or_else(|| vec![0.0; total]);
                let b = get_in(1, &cache).unwrap_or_else(|| vec![0.0; total]);
                let m = get_in(2, &cache);
                cache.insert((nid, 0), cpu_combine(&a, &b, m.as_deref(), *mode, *ratio));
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
    Err("No Output node found in graph".to_string())
}
