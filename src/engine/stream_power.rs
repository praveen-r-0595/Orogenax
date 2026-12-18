use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use crate::engine::droplet_erosion::thermal_stabilize_cpu;

#[derive(Clone, Copy, Debug)]
pub struct StreamPowerParams {
    pub iterations: u32,
    pub erodibility: f32,
    pub uplift: f32,
    pub area_exponent: f32,
    pub slope_exponent: f32,
    pub talus_angle: f32,
    pub strata_strength: f32,
    pub strata_freq: f32,
    pub alluvial_fill: f32,
}

#[derive(Clone, Debug)]
pub struct StreamPowerResult {
    pub height: Vec<f32>,
    pub drainage: Vec<f32>,
    pub wear: Vec<f32>,
    pub deposition: Vec<f32>,
}

#[derive(Copy, Clone)]
struct SpFloodCell {
    elev: f32,
    idx: usize,
}

impl PartialEq for SpFloodCell {
    fn eq(&self, other: &Self) -> bool {
        self.elev.to_bits() == other.elev.to_bits() && self.idx == other.idx
    }
}
impl Eq for SpFloodCell {}
impl Ord for SpFloodCell {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .elev
            .total_cmp(&self.elev)
            .then_with(|| self.idx.cmp(&other.idx))
    }
}
impl PartialOrd for SpFloodCell {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[inline]
fn strata_hardness(x: usize, y: usize, res: usize, h: f32, mask_v: f32, strata_str: f32, strata_freq: f32) -> f32 {
    if strata_str <= 0.001 {
        return mask_v;
    }
    let denom = (res.saturating_sub(1)).max(1) as f32;
    let u = x as f32 / denom;
    let v = y as f32 / denom;
    let ph = (h + (u * 0.14 + v * 0.18)) * strata_freq.max(1.0);
    let band = (0.5 + 0.5 * (ph * std::f32::consts::TAU).sin()).clamp(0.0, 1.0);
    let s = band * band * (3.0 - 2.0 * band);
    (mask_v * (1.0 - strata_str) + (0.25 + 0.75 * s) * strata_str).clamp(0.08, 1.0)
}

/// Priority-Flood depression fill + TRUE steepest-descent D8 receiver tree on the filled DEM
/// (with deterministic tie-break jitter to eliminate 45/90-degree axial stair-stepping).
fn build_drainage_tree(heights: &[f32], res: usize) -> (Vec<f32>, Vec<usize>, Vec<f32>, Vec<usize>) {
    let total = res * res;
    let mut visited = vec![false; total];
    let mut filled = heights.to_vec();
    let mut heap = BinaryHeap::with_capacity(res * 4);
    let mut pf_receiver: Vec<usize> = (0..total).collect();
    let mut pf_dist = vec![1.0f32; total];

    const DIRS: [(isize, isize, f32); 8] = [
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, std::f32::consts::SQRT_2),
        (1, -1, std::f32::consts::SQRT_2),
        (-1, 1, std::f32::consts::SQRT_2),
        (1, 1, std::f32::consts::SQRT_2),
    ];

    for y in 0..res {
        for x in 0..res {
            if x == 0 || y == 0 || x + 1 == res || y + 1 == res {
                let idx = y * res + x;
                visited[idx] = true;
                heap.push(SpFloodCell {
                    elev: heights[idx],
                    idx,
                });
            }
        }
    }

    while let Some(SpFloodCell { elev, idx }) = heap.pop() {
        let x = (idx % res) as isize;
        let y = (idx / res) as isize;
        for (dx, dy, d) in DIRS {
            let nx = x + dx;
            let ny = y + dy;
            if nx < 0 || ny < 0 || nx >= res as isize || ny >= res as isize {
                continue;
            }
            let nidx = (ny as usize) * res + (nx as usize);
            if visited[nidx] {
                continue;
            }
            visited[nidx] = true;
            let nh = heights[nidx].max(elev + 1e-5);
            filled[nidx] = nh;
            pf_receiver[nidx] = idx;
            pf_dist[nidx] = d;
            heap.push(SpFloodCell { elev: nh, idx: nidx });
        }
    }

    // Compute true steepest-descent receiver on the filled DEM for every interior cell.
    let mut receiver = pf_receiver.clone();
    let mut dist = pf_dist.clone();
    for y in 1..(res.saturating_sub(1)) {
        for x in 1..(res.saturating_sub(1)) {
            let idx = y * res + x;
            let h0 = filled[idx];
            let mut best_score = 0.0f32;
            let mut best_r = pf_receiver[idx];
            let mut best_d = pf_dist[idx];
            for (di, &(dx, dy, d)) in DIRS.iter().enumerate() {
                let nidx = ((y as isize + dy) as usize) * res + ((x as isize + dx) as usize);
                let drop = h0 - filled[nidx];
                if drop > 0.0 {
                    // Small deterministic per-cell hash jitter breaks 45/90-degree grid bias.
                    let mut h = (idx as u32)
                        .wrapping_mul(747_796_405)
                        .wrapping_add((di as u32).wrapping_mul(2_891_336_453));
                    h = ((h >> ((h >> 28).wrapping_add(4))) ^ h).wrapping_mul(277_803_737);
                    let jitter = ((h >> 22) ^ h) as f32 / (u32::MAX as f32);
                    let score = (drop / d) * (1.0 + 0.08 * jitter);
                    if score > best_score {
                        best_score = score;
                        best_r = nidx;
                        best_d = d;
                    }
                }
            }
            receiver[idx] = best_r;
            dist[idx] = best_d;
        }
    }

    // Topological order ascending by filled elevation respects the exact steepest-descent DAG.
    let mut order: Vec<usize> = (0..total).collect();
    order.sort_unstable_by(|&a, &b| filled[a].total_cmp(&filled[b]).then_with(|| a.cmp(&b)));

    (filled, receiver, dist, order)
}

fn bilinear_resample(src: &[f32], src_res: usize, dst_res: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; dst_res * dst_res];
    let sm = (src_res - 1) as f32;
    let dm = (dst_res - 1).max(1) as f32;
    for y in 0..dst_res {
        let v = (y as f32 / dm) * sm;
        let y0 = (v.floor() as usize).min(src_res - 1);
        let y1 = (y0 + 1).min(src_res - 1);
        let fy = v - y0 as f32;
        for x in 0..dst_res {
            let u = (x as f32 / dm) * sm;
            let x0 = (u.floor() as usize).min(src_res - 1);
            let x1 = (x0 + 1).min(src_res - 1);
            let fx = u - x0 as f32;
            let a = src[y0 * src_res + x0];
            let b = src[y0 * src_res + x1];
            let c = src[y1 * src_res + x0];
            let d = src[y1 * src_res + x1];
            dst[y * dst_res + x] = (a + (b - a) * fx) * (1.0 - fy) + (c + (d - c) * fx) * fy;
        }
    }
    dst
}

fn simulate_sp_level(
    height: &mut [f32],
    rain_mask: Option<&[f32]>,
    hardness_mask: Option<&[f32]>,
    res: usize,
    iters: u32,
    params: StreamPowerParams,
    cancel: Option<&AtomicBool>,
    progress_range: (f32, f32),
    on_progress: &mut dyn FnMut(f32),
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let total = res * res;
    let orig = height.to_vec();
    let mut area = vec![1.0f32; total];
    let mut drainage_acc = vec![0.0f32; total];
    let mut dep_acc = vec![0.0f32; total];

    let cell_size = 1.0 / (res.saturating_sub(1)).max(1) as f32;
    let cell_area = cell_size * cell_size;
    let m_exp = params.area_exponent.clamp(0.25, 0.85);
    let n_exp = params.slope_exponent.clamp(0.75, 1.5);
    let k_base = params.erodibility.clamp(0.01, 4.0) * 0.12;
    let uplift = params.uplift.clamp(0.0, 0.05);
    let alluvial = params.alluvial_fill.clamp(0.0, 1.0);
    let dt = 1.0f32;

    for it in 0..iters {
        if it & 3 == 3 {
            if let Some(c) = cancel {
                if c.load(AtomicOrdering::Relaxed) {
                    break;
                }
            }
        }
        let (filled, receiver, dist, order) = build_drainage_tree(height, res);

        // 1. Optional gentle alluvial filling of enclosed basins.
        if alluvial > 0.001 {
            let f_blend = (alluvial * 0.14).clamp(0.0, 0.35);
            for i in 0..total {
                let fill_d = (filled[i] - height[i]).max(0.0);
                if fill_d > 1e-5 {
                    let add = fill_d * f_blend;
                    height[i] += add;
                    dep_acc[i] += add;
                }
            }
        }

        // 2. Accumulate drainage area from highest to lowest (reverse stack order).
        for i in 0..total {
            let rain = rain_mask
                .and_then(|rm| rm.get(i).copied())
                .map(|v| v.clamp(0.0, 1.0))
                .unwrap_or(1.0);
            area[i] = cell_area * rain.max(0.02);
        }
        for &idx in order.iter().rev() {
            let rcv = receiver[idx];
            if rcv != idx {
                area[rcv] += area[idx];
            }
        }

        // 3. Implicit Braun & Willett (2013) update from lowest to highest (unconditionally stable!).
        for &idx in &order {
            let rcv = receiver[idx];
            if rcv == idx {
                continue;
            }
            let x = idx % res;
            let y = idx / res;
            let base_hard = hardness_mask
                .and_then(|hm| hm.get(idx).copied())
                .map(|v| v.clamp(0.08, 1.0))
                .unwrap_or(0.5);
            let hard = strata_hardness(
                x,
                y,
                res,
                height[idx],
                base_hard,
                params.strata_strength,
                params.strata_freq,
            );
            let k_local = k_base * (1.15 - 0.85 * hard);
            let dx = dist[idx] * cell_size;
            let h_rcv = height[rcv];
            let h_up = height[idx] + uplift * 0.25 * dt;
            let a_pow = area[idx].max(cell_area).powf(m_exp);
            let f_lin = dt * k_local * a_pow / dx.max(1e-5);

            // Implicit linear solve (exact for n=1) with gentle Newton step for n != 1.
            let mut h_new = (h_up + f_lin * h_rcv) / (1.0 + f_lin);
            if (n_exp - 1.0).abs() > 0.03 && h_new > h_rcv {
                let f_n = dt * k_local * a_pow / dx.powf(n_exp);
                for _ in 0..2 {
                    let diff = (h_new - h_rcv).max(1e-6);
                    let fv = h_new - h_up + f_n * diff.powf(n_exp);
                    let df = 1.0 + f_n * n_exp * diff.powf(n_exp - 1.0);
                    h_new = (h_new - fv / df.max(1e-5)).max(h_rcv);
                }
            }
            height[idx] = h_new.clamp(-2.0, 4.0);
            drainage_acc[idx] += area[idx];
        }

        // 4. Conservative thermal hillslope diffusion + light isotropic smoothing
        // gives wide organic valleys instead of razor-thin 1px D8 V-scratches.
        thermal_stabilize_cpu(height, res, 3, params.talus_angle, 0.50);
        let src = height.to_vec();
        for y in 1..(res.saturating_sub(1)) {
            for x in 1..(res.saturating_sub(1)) {
                let i = y * res + x;
                let avg8 = (src[i - 1]
                    + src[i + 1]
                    + src[i - res]
                    + src[i + res]
                    + src[i - res - 1]
                    + src[i - res + 1]
                    + src[i + res - 1]
                    + src[i + res + 1])
                    * 0.125;
                height[i] = (src[i] + (avg8 - src[i]) * 0.10).clamp(-2.0, 4.0);
            }
        }
        let t = (it + 1) as f32 / iters.max(1) as f32;
        on_progress(progress_range.0 + (progress_range.1 - progress_range.0) * t);
    }

    let max_log = (1.0 + (total as f32)).ln().max(1.0);
    let mut drainage = vec![0.0f32; total];
    let mut wear = vec![0.0f32; total];
    let mut deposition = vec![0.0f32; total];
    let inv_iters = 1.0 / (iters.max(1) as f32);

    for i in 0..total {
        let cell_norm = ((drainage_acc[i] * inv_iters) / cell_area).max(0.0);
        drainage[i] = ((1.0 + cell_norm).ln() / max_log).clamp(0.0, 1.0);
        let dh = height[i] - orig[i];
        if dh < 0.0 {
            wear[i] = (1.0 - (dh * 12.0).exp()).clamp(0.0, 1.0);
        } else {
            dep_acc[i] += dh * 0.5;
        }
        deposition[i] = (1.0 - (-dep_acc[i].max(0.0) * 14.0).exp()).clamp(0.0, 1.0);
        if !height[i].is_finite() {
            height[i] = orig[i];
        }
    }

    (drainage, wear, deposition)
}

/// Fast continent-scale implicit Braun & Willett (2013) Fluvial Stream-Power Erosion.
/// Unconditionally stable, O(N log N), 100% deterministic.
pub fn simulate_stream_power(
    input_height: &[f32],
    rain_mask: Option<&[f32]>,
    hardness_mask: Option<&[f32]>,
    res: usize,
    params: StreamPowerParams,
    cancel: Option<&AtomicBool>,
) -> StreamPowerResult {
    simulate_stream_power_with_progress(
        input_height,
        rain_mask,
        hardness_mask,
        res,
        params,
        cancel,
        |_| {},
    )
}

pub fn simulate_stream_power_with_progress(
    input_height: &[f32],
    rain_mask: Option<&[f32]>,
    hardness_mask: Option<&[f32]>,
    res: usize,
    params: StreamPowerParams,
    cancel: Option<&AtomicBool>,
    mut on_progress: impl FnMut(f32),
) -> StreamPowerResult {
    let total = res * res;
    let mut height = input_height.to_vec();
    if res < 4 || height.len() != total {
        return StreamPowerResult {
            height,
            drainage: vec![0.0; total],
            wear: vec![0.0; total],
            deposition: vec![0.0; total],
        };
    }

    let iters = params.iterations.clamp(1, 64);

    if res >= 512 {
        // 2-level coarse-to-fine pyramid so continental river networks establish instantly at 1K-4K.
        let c_res = (res / 2).max(256);
        let c_orig = bilinear_resample(&height, res, c_res);
        let mut c_h = c_orig.clone();
        let c_rain = rain_mask.map(|m| bilinear_resample(m, res, c_res));
        let c_hard = hardness_mask.map(|m| bilinear_resample(m, res, c_res));
        let c_iters = ((iters as f32) * 0.6).ceil() as u32;
        let f_iters = (iters.saturating_sub(c_iters / 2)).max(2);

        let (c_drain, c_wear, c_dep) = simulate_sp_level(
            &mut c_h,
            c_rain.as_deref(),
            c_hard.as_deref(),
            c_res,
            c_iters,
            params,
            cancel,
            (0.0, 0.45),
            &mut on_progress,
        );
        if cancel.map(|c| c.load(AtomicOrdering::Relaxed)).unwrap_or(false) {
            return StreamPowerResult {
                height,
                drainage: vec![0.0; total],
                wear: vec![0.0; total],
                deposition: vec![0.0; total],
            };
        }
        let delta: Vec<f32> = c_h.iter().zip(c_orig.iter()).map(|(a, b)| a - b).collect();
        let up_delta = bilinear_resample(&delta, c_res, res);
        for i in 0..total {
            height[i] = (height[i] + up_delta[i]).clamp(-2.0, 4.0);
        }
        let (mut f_drain, mut f_wear, mut f_dep) = simulate_sp_level(
            &mut height,
            rain_mask,
            hardness_mask,
            res,
            f_iters,
            params,
            cancel,
            (0.45, 1.0),
            &mut on_progress,
        );
        let up_drain = bilinear_resample(&c_drain, c_res, res);
        let up_wear = bilinear_resample(&c_wear, c_res, res);
        let up_dep = bilinear_resample(&c_dep, c_res, res);
        for i in 0..total {
            f_drain[i] = (f_drain[i] * 0.72 + up_drain[i] * 0.28).clamp(0.0, 1.0);
            f_wear[i] = (f_wear[i] * 0.72 + up_wear[i] * 0.28).clamp(0.0, 1.0);
            f_dep[i] = (f_dep[i] * 0.72 + up_dep[i] * 0.28).clamp(0.0, 1.0);
        }
        StreamPowerResult {
            height,
            drainage: f_drain,
            wear: f_wear,
            deposition: f_dep,
        }
    } else {
        let (drainage, wear, deposition) = simulate_sp_level(
            &mut height,
            rain_mask,
            hardness_mask,
            res,
            iters,
            params,
            cancel,
            (0.0, 1.0),
            &mut on_progress,
        );
        StreamPowerResult {
            height,
            drainage,
            wear,
            deposition,
        }
    }
}
