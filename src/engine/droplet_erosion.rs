use std::sync::atomic::{AtomicBool, Ordering};

use rayon::prelude::*;

use crate::core::seed::DeterministicRng;

#[derive(Clone, Copy, Debug)]
pub struct DropletParams {
    pub droplets: u32,
    pub inertia: f32,
    pub sediment_capacity: f32,
    pub min_slope: f32,
    pub erode_speed: f32,
    pub deposit_speed: f32,
    pub evaporate_speed: f32,
    pub gravity: f32,
    pub max_steps: u32,
    pub radius: u32,
    pub seed: u64,
}

#[derive(Clone, Debug)]
pub struct DropletResult {
    pub height: Vec<f32>,
    pub flow: Vec<f32>,
    pub wear: Vec<f32>,
    pub deposition: Vec<f32>,
}

/// Compact O(r^2) relative brush kernel (zero per-pixel memory blow-up at 2K/4K/8K).
fn build_relative_brush(radius: i32) -> Vec<(i32, i32, f32)> {
    let r = radius.clamp(1, 10);
    let r_f = r as f32;
    let mut taps = Vec::new();
    let mut sum = 0.0f32;
    for dy in -r..=r {
        for dx in -r..=r {
            let d = ((dx * dx + dy * dy) as f32).sqrt();
            if d <= r_f + 0.01 {
                // Smooth cosine-like cone weight for clean rounded channels.
                let t = (1.0 - d / (r_f + 0.25)).max(0.0);
                let w = t * t * (3.0 - 2.0 * t);
                if w > 1e-4 {
                    taps.push((dx, dy, w));
                    sum += w;
                }
            }
        }
    }
    if sum > 1e-6 {
        for tap in &mut taps {
            tap.2 /= sum;
        }
    }
    taps
}

#[inline]
fn sample_height_and_grad(map: &[f32], res: usize, pos_x: f32, pos_y: f32) -> (f32, f32, f32) {
    let max_c = (res - 2) as f32;
    let cx = pos_x.clamp(0.0, max_c);
    let cy = pos_y.clamp(0.0, max_c);
    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let u = cx - x0 as f32;
    let v = cy - y0 as f32;
    let idx = y0 * res + x0;

    let h00 = map[idx];
    let h10 = map[idx + 1];
    let h01 = map[idx + res];
    let h11 = map[idx + res + 1];

    let gx = (h10 - h00) * (1.0 - v) + (h11 - h01) * v;
    let gy = (h01 - h00) * (1.0 - u) + (h11 - h10) * u;
    let h = h00 * (1.0 - u) * (1.0 - v)
        + h10 * u * (1.0 - v)
        + h01 * (1.0 - u) * v
        + h11 * u * v;
    (h, gx, gy)
}

/// Apply a compact relative brush symmetrically at `(cx, cy)`, normalizing weights inside bounds.
#[inline]
fn apply_brush_delta(
    height: &mut [f32],
    mask: &mut [f32],
    res: usize,
    cx: i32,
    cy: i32,
    brush: &[(i32, i32, f32)],
    amount: f32,
    mask_gain: f32,
    clamp_min: f32,
    clamp_max: f32,
) {
    let max_i = res as i32;
    let mut wsum = 0.0f32;
    for &(dx, dy, w) in brush {
        let nx = cx + dx;
        let ny = cy + dy;
        if nx >= 0 && nx < max_i && ny >= 0 && ny < max_i {
            wsum += w;
        }
    }
    if wsum <= 1e-6 {
        return;
    }
    let inv_w = 1.0 / wsum;
    for &(dx, dy, w) in brush {
        let nx = cx + dx;
        let ny = cy + dy;
        if nx >= 0 && nx < max_i && ny >= 0 && ny < max_i {
            let idx = (ny as usize) * res + (nx as usize);
            let d = amount * (w * inv_w);
            height[idx] = (height[idx] + d).clamp(clamp_min, clamp_max);
            mask[idx] += d.abs() * mask_gain;
        }
    }
}

/// Basin-filling deposition brush: weights lower cells higher so sediment fills depressions
/// smoothly and can never stack conical pimples on top of bumps.
#[inline]
fn apply_deposit_brush(
    height: &mut [f32],
    mask: &mut [f32],
    res: usize,
    cx: i32,
    cy: i32,
    brush: &[(i32, i32, f32)],
    amount: f32,
    mask_gain: f32,
    clamp_min: f32,
    clamp_max: f32,
) {
    let max_i = res as i32;
    let mut h_max = f32::NEG_INFINITY;
    for &(dx, dy, _) in brush {
        let nx = cx + dx;
        let ny = cy + dy;
        if nx >= 0 && nx < max_i && ny >= 0 && ny < max_i {
            let h = height[(ny as usize) * res + (nx as usize)];
            if h > h_max {
                h_max = h;
            }
        }
    }
    if !h_max.is_finite() {
        return;
    }
    let mut wsum = 0.0f32;
    for &(dx, dy, w) in brush {
        let nx = cx + dx;
        let ny = cy + dy;
        if nx >= 0 && nx < max_i && ny >= 0 && ny < max_i {
            let h = height[(ny as usize) * res + (nx as usize)];
            let fill_bias = (h_max - h).max(0.0) + 0.002;
            wsum += w * fill_bias;
        }
    }
    if wsum <= 1e-6 {
        return;
    }
    let inv_w = 1.0 / wsum;
    for &(dx, dy, w) in brush {
        let nx = cx + dx;
        let ny = cy + dy;
        if nx >= 0 && nx < max_i && ny >= 0 && ny < max_i {
            let idx = (ny as usize) * res + (nx as usize);
            let fill_bias = (h_max - height[idx]).max(0.0) + 0.002;
            let d = amount * (w * fill_bias * inv_w);
            height[idx] = (height[idx] + d).clamp(clamp_min, clamp_max);
            mask[idx] += d * mask_gain;
        }
    }
}

/// Downsample scalar field with bilinear/tent filter to `dst_res`.
fn downsample_scalar(src: &[f32], src_res: usize, dst_res: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; dst_res * dst_res];
    let src_max = (src_res - 1) as f32;
    let dst_max = (dst_res - 1).max(1) as f32;
    dst.par_chunks_mut(dst_res).enumerate().for_each(|(y, row)| {
        let v = (y as f32 / dst_max) * src_max;
        let y0 = (v.floor() as usize).min(src_res - 1);
        let y1 = (y0 + 1).min(src_res - 1);
        let fy = v - y0 as f32;
        for (x, cell) in row.iter_mut().enumerate() {
            let u = (x as f32 / dst_max) * src_max;
            let x0 = (u.floor() as usize).min(src_res - 1);
            let x1 = (x0 + 1).min(src_res - 1);
            let fx = u - x0 as f32;
            let a = src[y0 * src_res + x0];
            let b = src[y0 * src_res + x1];
            let c = src[y1 * src_res + x0];
            let d = src[y1 * src_res + x1];
            let top = a + (b - a) * fx;
            let bot = c + (d - c) * fx;
            *cell = top + (bot - top) * fy;
        }
    });
    dst
}

/// Bilinearly upsample `src` to `dst_res`.
fn upsample_scalar(src: &[f32], src_res: usize, dst_res: usize) -> Vec<f32> {
    downsample_scalar(src, src_res, dst_res)
}

/// Strictly mass-conserving 2-pass 8-neighbor thermal stabilization pass (order-independent).
pub fn thermal_stabilize_cpu(height: &mut [f32], res: usize, iterations: u32, repose_deg: f32, strength: f32) {
    let total = res * res;
    if res < 3 || height.len() != total || iterations == 0 {
        return;
    }
    let slope_scale = (0.325 * (res - 1) as f32).max(1.0);
    let thresh = repose_deg.clamp(5.0, 82.0).to_radians().tan() / slope_scale;
    let t_diag = thresh * std::f32::consts::SQRT_2;
    let str_c = strength.clamp(0.0, 1.0);
    let mut flux_c = vec![[0.0f32; 4]; total]; // L, R, T, B
    let mut flux_d = vec![[0.0f32; 4]; total]; // TL, TR, BL, BR
    let mut next_h = vec![0.0f32; total];

    for _ in 0..iterations {
        let src = &*height;
        flux_c
            .par_chunks_mut(res)
            .zip(flux_d.par_chunks_mut(res))
            .enumerate()
            .for_each(|(y, (fc_row, fd_row))| {
                for x in 0..res {
                    let idx = y * res + x;
                    let h = src[idx];
                    let el = if x > 0 { (h - src[idx - 1] - thresh).max(0.0) } else { 0.0 };
                    let er = if x + 1 < res { (h - src[idx + 1] - thresh).max(0.0) } else { 0.0 };
                    let et = if y > 0 { (h - src[idx - res] - thresh).max(0.0) } else { 0.0 };
                    let eb = if y + 1 < res { (h - src[idx + res] - thresh).max(0.0) } else { 0.0 };
                    let etl = if x > 0 && y > 0 { (h - src[idx - res - 1] - t_diag).max(0.0) } else { 0.0 };
                    let etr = if x + 1 < res && y > 0 { (h - src[idx - res + 1] - t_diag).max(0.0) } else { 0.0 };
                    let ebl = if x > 0 && y + 1 < res { (h - src[idx + res - 1] - t_diag).max(0.0) } else { 0.0 };
                    let ebr = if x + 1 < res && y + 1 < res { (h - src[idx + res + 1] - t_diag).max(0.0) } else { 0.0 };
                    let sum_e = el + er + et + eb + etl + etr + ebl + ebr;
                    if sum_e <= 1e-7 {
                        fc_row[x] = [0.0; 4];
                        fd_row[x] = [0.0; 4];
                    } else {
                        let max_e = el.max(er).max(et.max(eb)).max(etl.max(etr).max(ebl.max(ebr)));
                        let sc = (0.42 * str_c * max_e) / sum_e;
                        fc_row[x] = [el * sc, er * sc, et * sc, eb * sc];
                        fd_row[x] = [etl * sc, etr * sc, ebl * sc, ebr * sc];
                    }
                }
            });

        let fc_ref = &flux_c;
        let fd_ref = &flux_d;
        next_h.par_chunks_mut(res).enumerate().for_each(|(y, row)| {
            for x in 0..res {
                let idx = y * res + x;
                let fc = fc_ref[idx];
                let fd = fd_ref[idx];
                let out_s = fc[0] + fc[1] + fc[2] + fc[3] + fd[0] + fd[1] + fd[2] + fd[3];
                let in_l = if x > 0 { fc_ref[idx - 1][1] } else { 0.0 };
                let in_r = if x + 1 < res { fc_ref[idx + 1][0] } else { 0.0 };
                let in_t = if y > 0 { fc_ref[idx - res][3] } else { 0.0 };
                let in_b = if y + 1 < res { fc_ref[idx + res][2] } else { 0.0 };
                let in_tl = if x > 0 && y > 0 { fd_ref[idx - res - 1][3] } else { 0.0 };
                let in_tr = if x + 1 < res && y > 0 { fd_ref[idx - res + 1][2] } else { 0.0 };
                let in_bl = if x > 0 && y + 1 < res { fd_ref[idx + res - 1][1] } else { 0.0 };
                let in_br = if x + 1 < res && y + 1 < res { fd_ref[idx + res + 1][0] } else { 0.0 };
                let in_s = in_l + in_r + in_t + in_b + in_tl + in_tr + in_bl + in_br;
                row[x] = (src[idx] + in_s - out_s).clamp(-2.0, 4.0);
            }
        });
        height.copy_from_slice(&next_h);
    }
}

fn simulate_droplet_stage(
    height: &mut [f32],
    flow: &mut [f32],
    wear: &mut [f32],
    deposition: &mut [f32],
    rain_mask: Option<&[f32]>,
    hardness_mask: Option<&[f32]>,
    res: usize,
    droplets: u32,
    params: DropletParams,
    brush_radius: i32,
    seed: u64,
    cancel: Option<&AtomicBool>,
    progress_range: (f32, f32),
    on_progress: &mut dyn FnMut(f32),
) {
    let erode_brush = build_relative_brush(brush_radius);
    let dep_brush = build_relative_brush((brush_radius + 1).min(8));
    let mut rng = DeterministicRng::new(seed);

    let inertia = params.inertia.clamp(0.0, 0.98);
    let erode_speed = params.erode_speed.clamp(0.0, 1.0);
    let deposit_speed = params.deposit_speed.clamp(0.0, 1.0);
    let evap_speed = params.evaporate_speed.clamp(0.0, 0.95);
    let min_slope = params.min_slope.max(1e-4);
    let gravity = params.gravity.max(0.1);
    let capacity_mul = params.sediment_capacity.max(0.05);
    let res_scale = (res as f32 / 256.0).clamp(0.5, 4.0);
    let max_steps = ((params.max_steps as f32) * res_scale.sqrt()).round().clamp(8.0, 256.0) as u32;
    let spawn_max = (res - 2) as f32;
    // Viewport-calibrated slope scale: keeps erosion strength consistent across resolutions.
    let slope_scale = (0.325 * (res - 1) as f32).max(1.0);
    let denom = droplets.max(1) as f32;

    for i in 0..droplets {
        if i & 255 == 0 {
            if let Some(c) = cancel {
                if c.load(Ordering::Relaxed) {
                    break;
                }
            }
        }
        if i & 1023 == 0 {
            let t = i as f32 / denom;
            on_progress(progress_range.0 + (progress_range.1 - progress_range.0) * t);
        }
        let mut px = rng.next_f32() * spawn_max;
        let mut py = rng.next_f32() * spawn_max;

        if let Some(mask) = rain_mask {
            let sx = (px as usize).min(res - 1);
            let sy = (py as usize).min(res - 1);
            if rng.next_f32() > mask[sy * res + sx].clamp(0.0, 1.0) {
                continue;
            }
        }

        let mut dir_x = 0.0f32;
        let mut dir_y = 0.0f32;
        let mut speed = 1.0f32;
        let mut water = 1.0f32;
        let mut sediment = 0.0f32;

        for _step in 0..max_steps {
            let node_x = (px as usize).min(res - 2);
            let node_y = (py as usize).min(res - 2);
            let droplet_idx = node_y * res + node_x;

            let (old_h, gx, gy) = sample_height_and_grad(height, res, px, py);
            flow[droplet_idx] += water * 0.08;

            let g_len = (gx * gx + gy * gy).sqrt();
            let (ngx, ngy) = if g_len > 1e-6 { (gx / g_len, gy / g_len) } else { (0.0, 0.0) };
            dir_x = dir_x * inertia - ngx * (1.0 - inertia);
            dir_y = dir_y * inertia - ngy * (1.0 - inertia);
            let len = (dir_x * dir_x + dir_y * dir_y).sqrt();
            if len > 1e-6 {
                dir_x /= len;
                dir_y /= len;
            } else {
                let ang = rng.next_f32() * std::f32::consts::TAU;
                dir_x = ang.cos();
                dir_y = ang.sin();
            }

            let new_x = px + dir_x;
            let new_y = py + dir_y;
            if new_x < 0.0 || new_x >= (res - 1) as f32 || new_y < 0.0 || new_y >= (res - 1) as f32 {
                break;
            }

            let (new_h, _, _) = sample_height_and_grad(height, res, new_x, new_y);
            let delta_h = new_h - old_h;
            let phys_drop = (-delta_h * slope_scale).max(min_slope * 10.0);
            let cap = phys_drop * speed * water * capacity_mul * 0.0045;

            if sediment > cap || delta_h > 0.0 {
                let amount = if delta_h > 0.0 {
                    speed *= 0.65;
                    (delta_h * 0.45).min(sediment).min(0.0035)
                } else {
                    ((sediment - cap) * deposit_speed * 0.75).min(0.004)
                };
                sediment = (sediment - amount).max(0.0);
                // Basin-filling circular deposition brush eliminates conical pimples.
                apply_deposit_brush(
                    height,
                    deposition,
                    res,
                    node_x as i32,
                    node_y as i32,
                    &dep_brush,
                    amount,
                    22.0,
                    -1.5,
                    4.0,
                );
            } else {
                let hard = hardness_mask
                    .and_then(|hm| hm.get(droplet_idx).copied())
                    .map(|v| v.clamp(0.0, 1.0))
                    .unwrap_or(0.5);
                let erodibility = 1.12 - 0.85 * hard;
                // Strictly capped by local step drop so droplets never puncture vertical pinholes.
                let max_cut = ((-delta_h).max(1e-5) * 0.65).min(0.015);
                let erode_amt = ((cap - sediment) * erode_speed * erodibility).min(max_cut);
                apply_brush_delta(
                    height,
                    wear,
                    res,
                    node_x as i32,
                    node_y as i32,
                    &erode_brush,
                    -erode_amt,
                    22.0,
                    -1.5,
                    4.0,
                );
                sediment += erode_amt;
            }

            let speed_sq = (speed * speed + (-delta_h * slope_scale) * gravity * 0.12).clamp(0.04, 16.0);
            speed = speed_sq.sqrt();
            water *= 1.0 - evap_speed;
            px = new_x;
            py = new_y;
            if water < 1e-3 {
                break;
            }
        }
    }
}

pub fn simulate_droplet_erosion(
    input_height: &[f32],
    rain_mask: Option<&[f32]>,
    res: usize,
    params: DropletParams,
    cancel: Option<&AtomicBool>,
) -> DropletResult {
    simulate_droplet_erosion_with_hardness(input_height, rain_mask, None, res, params, cancel)
}

pub fn simulate_droplet_erosion_with_hardness(
    input_height: &[f32],
    rain_mask: Option<&[f32]>,
    hardness_mask: Option<&[f32]>,
    res: usize,
    params: DropletParams,
    cancel: Option<&AtomicBool>,
) -> DropletResult {
    simulate_droplet_erosion_with_progress(
        input_height,
        rain_mask,
        hardness_mask,
        res,
        params,
        cancel,
        |_| {},
    )
}

pub fn simulate_droplet_erosion_with_progress(
    input_height: &[f32],
    rain_mask: Option<&[f32]>,
    hardness_mask: Option<&[f32]>,
    res: usize,
    params: DropletParams,
    cancel: Option<&AtomicBool>,
    mut on_progress: impl FnMut(f32),
) -> DropletResult {
    let n = res * res;
    let mut height = input_height.to_vec();
    let mut flow = vec![0.0f32; n];
    let mut wear = vec![0.0f32; n];
    let mut deposition = vec![0.0f32; n];
    if res < 4 || height.len() != n {
        return DropletResult {
            height,
            flow,
            wear,
            deposition,
        };
    }

    let base_radius = (params.radius as i32).clamp(1, 8);

    // 2-stage coarse-to-fine simulation at >= 256 so droplets carve long branching gullies.
    if res >= 256 && params.droplets >= 2000 {
        let c_res = (res / 2).max(128);
        let c_orig = downsample_scalar(&height, res, c_res);
        let mut c_h = c_orig.clone();
        let mut c_flow = vec![0.0f32; c_res * c_res];
        let mut c_wear = vec![0.0f32; c_res * c_res];
        let mut c_dep = vec![0.0f32; c_res * c_res];
        let c_rain = rain_mask.map(|m| downsample_scalar(m, res, c_res));
        let c_hard = hardness_mask.map(|m| downsample_scalar(m, res, c_res));

        let coarse_drops = ((params.droplets as f32) * 0.35).round() as u32;
        let fine_drops = params.droplets.saturating_sub(coarse_drops);
        let c_radius = (base_radius / 2).max(2);

        simulate_droplet_stage(
            &mut c_h,
            &mut c_flow,
            &mut c_wear,
            &mut c_dep,
            c_rain.as_deref(),
            c_hard.as_deref(),
            c_res,
            coarse_drops,
            params,
            c_radius,
            params.seed ^ 0x517c_c1b7_2722_0a95,
            cancel,
            (0.0, 0.35),
            &mut on_progress,
        );

        let cancelled = cancel.map(|c| c.load(Ordering::Relaxed)).unwrap_or(false);
        if !cancelled {
            let c_delta: Vec<f32> = c_h.iter().zip(c_orig.iter()).map(|(a, b)| a - b).collect();
            let up_delta = upsample_scalar(&c_delta, c_res, res);
            let up_flow = upsample_scalar(&c_flow, c_res, res);
            let up_wear = upsample_scalar(&c_wear, c_res, res);
            let up_dep = upsample_scalar(&c_dep, c_res, res);
            for i in 0..n {
                height[i] = (height[i] + up_delta[i]).clamp(-2.0, 4.0);
                flow[i] = up_flow[i] * 0.65;
                wear[i] = up_wear[i] * 0.65;
                deposition[i] = up_dep[i] * 0.65;
            }
            thermal_stabilize_cpu(&mut height, res, 2, 42.0, 0.45);
            on_progress(0.35);

            simulate_droplet_stage(
                &mut height,
                &mut flow,
                &mut wear,
                &mut deposition,
                rain_mask,
                hardness_mask,
                res,
                fine_drops,
                params,
                base_radius,
                params.seed,
                cancel,
                (0.35, 0.95),
                &mut on_progress,
            );
        }
    } else {
        simulate_droplet_stage(
            &mut height,
            &mut flow,
            &mut wear,
            &mut deposition,
            rain_mask,
            hardness_mask,
            res,
            params.droplets,
            params,
            base_radius,
            params.seed,
            cancel,
            (0.0, 0.95),
            &mut on_progress,
        );
    }

    on_progress(0.95);
    // Light conservative thermal pass smooths any micro-pitting and keeps banks crisp.
    thermal_stabilize_cpu(&mut height, res, 3, 38.0, 0.45);

    // Smooth tone-mapped normalization eliminates harsh binary speckle masks.
    flow.par_iter_mut().for_each(|v| {
        *v = (1.0 - (-v.max(0.0) * 1.4).exp()).clamp(0.0, 1.0);
    });
    wear.par_iter_mut().for_each(|v| {
        *v = (1.0 - (-v.max(0.0) * 1.2).exp()).clamp(0.0, 1.0);
    });
    deposition.par_iter_mut().for_each(|v| {
        *v = (1.0 - (-v.max(0.0) * 1.35).exp()).clamp(0.0, 1.0);
    });
    height.par_iter_mut().for_each(|v| {
        if !v.is_finite() {
            *v = 0.0;
        }
    });

    DropletResult {
        height,
        flow,
        wear,
        deposition,
    }
}
