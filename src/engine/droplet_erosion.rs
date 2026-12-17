use std::sync::atomic::{AtomicBool, Ordering};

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

fn build_brush_offsets(res: usize, radius: i32) -> (Vec<Vec<i32>>, Vec<Vec<f32>>) {
    let n = res * res;
    let mut indices = vec![Vec::new(); n];
    let mut weights = vec![Vec::new(); n];
    let r = radius.max(1);
    let r_f = r as f32;

    let mut rel_dx = Vec::new();
    let mut rel_dy = Vec::new();
    let mut rel_w = Vec::new();
    for dy in -r..=r {
        for dx in -r..=r {
            let d = ((dx * dx + dy * dy) as f32).sqrt();
            if d <= r_f {
                rel_dx.push(dx);
                rel_dy.push(dy);
                rel_w.push((1.0 - d / (r_f + 0.001)).max(0.0));
            }
        }
    }

    for y in 0..res {
        for x in 0..res {
            let idx = y * res + x;
            let mut sum = 0.0f32;
            for k in 0..rel_dx.len() {
                let nx = x as i32 + rel_dx[k];
                let ny = y as i32 + rel_dy[k];
                if nx >= 0 && nx < res as i32 && ny >= 0 && ny < res as i32 {
                    indices[idx].push(ny * res as i32 + nx);
                    weights[idx].push(rel_w[k]);
                    sum += rel_w[k];
                }
            }
            if sum > 1e-6 {
                for w in &mut weights[idx] {
                    *w /= sum;
                }
            }
        }
    }

    (indices, weights)
}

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

    let (brush_indices, brush_weights) = build_brush_offsets(res, params.radius as i32);
    let mut rng = DeterministicRng::new(params.seed);

    let inertia = params.inertia.clamp(0.0, 0.99);
    let erode_speed = params.erode_speed.clamp(0.0, 1.0);
    let deposit_speed = params.deposit_speed.clamp(0.0, 1.0);
    let evap_speed = params.evaporate_speed.clamp(0.0, 0.95);
    let min_slope = params.min_slope.max(1e-4);
    let gravity = params.gravity.max(0.1);
    let capacity_mul = params.sediment_capacity.max(0.05);
    let max_steps = params.max_steps.max(4);
    let spawn_max = (res - 2) as f32;

    // Normalize gradient scale across resolutions so erosion strength stays resolution-independent.
    let slope_scale = (res as f32) * 0.08;

    for i in 0..params.droplets {
        if i & 255 == 0 {
            if let Some(c) = cancel {
                if c.load(Ordering::Relaxed) {
                    break;
                }
            }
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
            let cell_u = (px - node_x as f32).clamp(0.0, 1.0);
            let cell_v = (py - node_y as f32).clamp(0.0, 1.0);

            let (old_h, gx, gy) = sample_height_and_grad(&height, res, px, py);
            flow[droplet_idx] += water * 0.04;

            dir_x = dir_x * inertia - gx * (1.0 - inertia);
            dir_y = dir_y * inertia - gy * (1.0 - inertia);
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

            let (new_h, _, _) = sample_height_and_grad(&height, res, new_x, new_y);
            let delta_h = new_h - old_h;
            let cap = (-delta_h * slope_scale).max(min_slope) * speed * water * capacity_mul * 0.025;

            if sediment > cap || delta_h > 0.0 {
                let amount = if delta_h > 0.0 {
                    delta_h.min(sediment)
                } else {
                    (sediment - cap) * deposit_speed
                };
                sediment = (sediment - amount).max(0.0);
                let w00 = (1.0 - cell_u) * (1.0 - cell_v);
                let w10 = cell_u * (1.0 - cell_v);
                let w01 = (1.0 - cell_u) * cell_v;
                let w11 = cell_u * cell_v;

                height[droplet_idx] += amount * w00;
                height[droplet_idx + 1] += amount * w10;
                height[droplet_idx + res] += amount * w01;
                height[droplet_idx + res + 1] += amount * w11;

                deposition[droplet_idx] += amount * w00 * 12.0;
                deposition[droplet_idx + 1] += amount * w10 * 12.0;
                deposition[droplet_idx + res] += amount * w01 * 12.0;
                deposition[droplet_idx + res + 1] += amount * w11 * 12.0;
            } else {
                let hard = hardness_mask
                    .and_then(|hm| hm.get(droplet_idx).copied())
                    .map(|v| v.clamp(0.0, 1.0))
                    .unwrap_or(0.5);
                let erodibility = 1.15 - 0.9 * hard;
                let erode_amt =
                    ((cap - sediment) * erode_speed * erodibility).min((-delta_h).max(1e-5) * 0.9);
                let b_idx = &brush_indices[droplet_idx];
                let b_w = &brush_weights[droplet_idx];
                for k in 0..b_idx.len() {
                    let target = b_idx[k] as usize;
                    let d = erode_amt * b_w[k];
                    height[target] = (height[target] - d).max(-0.5);
                    wear[target] += d * 12.0;
                }
                sediment += erode_amt;
            }

            speed = (speed * speed + (-delta_h * slope_scale) * gravity).max(0.05).sqrt();
            water *= 1.0 - evap_speed;
            px = new_x;
            py = new_y;
            if water < 1e-3 {
                break;
            }
        }
    }

    for v in &mut flow {
        *v = (*v).clamp(0.0, 1.0);
    }
    for v in &mut wear {
        *v = (*v).clamp(0.0, 1.0);
    }
    for v in &mut deposition {
        *v = (*v).clamp(0.0, 1.0);
    }
    for v in &mut height {
        if !v.is_finite() {
            *v = 0.0;
        }
    }

    DropletResult {
        height,
        flow,
        wear,
        deposition,
    }
}
