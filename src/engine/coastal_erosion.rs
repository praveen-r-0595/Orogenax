use rayon::prelude::*;

use crate::engine::droplet_erosion::thermal_stabilize_cpu;
use crate::engine::hydrology::euclidean_distance_transform_nearest;

#[derive(Clone, Copy, Debug)]
pub struct CoastalParams {
    pub water_level: f32,
    pub wave_strength: f32,
    pub cliff_height: f32,
    pub beach_width: f32,
    pub shelf_depth: f32,
    pub erosion_passes: u32,
}

#[derive(Clone, Debug)]
pub struct CoastalResult {
    pub height: Vec<f32>,
    pub beach_mask: Vec<f32>,
    pub sea_cliff_mask: Vec<f32>,
    pub shoal_mask: Vec<f32>,
}

/// Fast O(N) wave-action Coastal Erosion:
/// - Signed 2D Euclidean Distance Transform from `water_level` shoreline
/// - Headland wave exposure estimate (more exposed capes erode harder into sea cliffs)
/// - Wave-cut cliff notching + conservative thermal cliff collapse
/// - Concave sandy beach & berm grading + shallow submerged shoal shelf
pub fn simulate_coastal_erosion(
    input_height: &[f32],
    mask: Option<&[f32]>,
    res: usize,
    params: CoastalParams,
) -> CoastalResult {
    let total = res * res;
    let mut height = input_height.to_vec();
    let mut beach_mask = vec![0.0f32; total];
    let mut sea_cliff_mask = vec![0.0f32; total];
    let mut shoal_mask = vec![0.0f32; total];

    if res < 4 || height.len() != total {
        return CoastalResult {
            height,
            beach_mask,
            sea_cliff_mask,
            shoal_mask,
        };
    }

    let wl = params.water_level;
    let wave = params.wave_strength.clamp(0.0, 2.0);
    let cliff_h = params.cliff_height.clamp(0.02, 0.8);
    let beach_w_px = (params.beach_width.clamp(0.005, 0.25) * res as f32).max(2.0);
    let shelf_d = params.shelf_depth.clamp(0.01, 0.5);
    let shelf_w_px = beach_w_px * 1.8;

    let mut is_water = vec![0.0f32; total];
    let mut is_land = vec![0.0f32; total];
    for i in 0..total {
        if height[i] <= wl {
            is_water[i] = 1.0;
        } else {
            is_land[i] = 1.0;
        }
    }

    let any_water = is_water.iter().any(|&v| v > 0.5);
    let any_land = is_land.iter().any(|&v| v > 0.5);
    if !any_water || !any_land {
        return CoastalResult {
            height,
            beach_mask,
            sea_cliff_mask,
            shoal_mask,
        };
    }

    // Distance from water on land cells, distance from land on water cells.
    let (dist_to_water, _) = euclidean_distance_transform_nearest(n_u(res), &is_water, 0.5);
    let (dist_to_land, _) = euclidean_distance_transform_nearest(n_u(res), &is_land, 0.5);

    let orig = height.clone();
    let probe_r = ((res as f32) * 0.035).round().clamp(2.0, 14.0) as isize;

    // Headland wave exposure: ratio of nearby water cells indicates cape vs sheltered bay.
    height.par_chunks_mut(res).enumerate().for_each(|(y, row)| {
        for (x, cell) in row.iter_mut().enumerate() {
            let idx = y * res + x;
            let m = mask
                .and_then(|mk| mk.get(idx).copied())
                .map(|v| v.clamp(0.0, 1.0))
                .unwrap_or(1.0);
            if m <= 1e-4 {
                continue;
            }
            let h = orig[idx];
            if h > wl {
                let d_px = dist_to_water[idx];
                if d_px <= beach_w_px * 2.2 {
                    // 8-direction ring water fraction estimates wave exposure.
                    let mut water_hits = 0.0f32;
                    for &(dx, dy) in &[
                        (-1, 0),
                        (1, 0),
                        (0, -1),
                        (0, 1),
                        (-1, -1),
                        (1, -1),
                        (-1, 1),
                        (1, 1),
                    ] {
                        let sx = (x as isize + dx * probe_r).clamp(0, res as isize - 1) as usize;
                        let sy = (y as isize + dy * probe_r).clamp(0, res as isize - 1) as usize;
                        if orig[sy * res + sx] <= wl {
                            water_hits += 1.0;
                        }
                    }
                    let exposure = (0.35 + (water_hits / 8.0) * 0.95).clamp(0.25, 1.3);
                    let above = h - wl;
                    let shore_t = (d_px / beach_w_px).clamp(0.0, 1.0);

                    if above <= cliff_h * 0.65 {
                        // Gentle concave sandy beach & low berm profile.
                        let beach_target = wl + (shore_t * shore_t * (3.0 - 2.0 * shore_t)) * cliff_h * 0.42;
                        let blend = (1.0 - shore_t).powf(1.2) * (wave * 0.55).clamp(0.0, 0.92) * m;
                        *cell = h + (beach_target - h) * blend;
                    } else if d_px <= beach_w_px * 1.4 {
                        // Wave-cut sea cliff notch: steeper face right above wave base on exposed capes.
                        let cliff_t = (1.0 - d_px / (beach_w_px * 1.4)).clamp(0.0, 1.0);
                        let notch = cliff_t * cliff_t * wave * exposure * 0.065 * m;
                        let h_min_cut = wl + 0.008;
                        *cell = (h - notch).max(h_min_cut);
                    }
                }
            } else {
                // Shallow submerged shoal shelf extending offshore.
                let d_px = dist_to_land[idx];
                if d_px <= shelf_w_px {
                    let t = (d_px / shelf_w_px).clamp(0.0, 1.0);
                    let shelf_target = wl - shelf_d * (t.powf(0.8));
                    let blend = (1.0 - t) * (wave * 0.5).clamp(0.0, 0.85) * m;
                    *cell = (h + (shelf_target - h) * blend).min(wl - 0.002);
                }
            }
        }
    });

    // Conservative thermal collapse softens wave-cut cliff overhangs into natural coastal bluffs.
    let passes = params.erosion_passes.clamp(1, 24);
    thermal_stabilize_cpu(&mut height, res, passes, 48.0, 0.55);

    // Compute clean output masks (Beach, SeaCliff, Shoal).
    let slope_scale = (0.325 * (res - 1) as f32).max(1.0);
    for y in 0..res {
        let y_t = y.saturating_sub(1);
        let y_b = (y + 1).min(res - 1);
        for x in 0..res {
            let x_l = x.saturating_sub(1);
            let x_r = (x + 1).min(res - 1);
            let idx = y * res + x;
            let h = height[idx];
            if !h.is_finite() {
                height[idx] = orig[idx];
                continue;
            }
            let gx = (height[y * res + x_r] - height[y * res + x_l]) * 0.5 * slope_scale;
            let gy = (height[y_b * res + x] - height[y_t * res + x]) * 0.5 * slope_scale;
            let slope_deg = (gx * gx + gy * gy).sqrt().atan().to_degrees();

            if h > wl {
                let d_px = dist_to_water[idx];
                let near_shore = (1.0 - (d_px / (beach_w_px * 1.4)).clamp(0.0, 1.0)).powf(1.1);
                let low_elev = 1.0 - ((h - wl) / (cliff_h * 0.75).max(0.02)).clamp(0.0, 1.0);
                let flat_f = 1.0 - ((slope_deg - 10.0) / 22.0).clamp(0.0, 1.0);
                beach_mask[idx] = (near_shore * low_elev * flat_f).clamp(0.0, 1.0);

                let cliff_prox = (1.0 - (d_px / (beach_w_px * 1.8)).clamp(0.0, 1.0)).powf(0.8);
                let steep_f = ((slope_deg - 24.0) / 28.0).clamp(0.0, 1.0);
                sea_cliff_mask[idx] = (cliff_prox * steep_f).clamp(0.0, 1.0);
            } else {
                let d_px = dist_to_land[idx];
                let offshore = 1.0 - (d_px / shelf_w_px).clamp(0.0, 1.0);
                let depth_f = 1.0 - ((wl - h) / shelf_d.max(0.02)).clamp(0.0, 1.0);
                shoal_mask[idx] = (offshore * depth_f).clamp(0.0, 1.0);
            }
        }
    }

    CoastalResult {
        height,
        beach_mask,
        sea_cliff_mask,
        shoal_mask,
    }
}

#[inline]
fn n_u(res: usize) -> usize {
    res
}
