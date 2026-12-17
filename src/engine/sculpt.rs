use bytemuck::{Pod, Zeroable};

use crate::graph::node::{BrushKind, BrushSymmetry};

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct SplineSegment {
    pub a: [f32; 2],
    pub b: [f32; 2],
    pub ha: f32,
    pub hb: f32,
    pub _pad: [f32; 2],
}

pub fn sample_grid_bilinear(grid: &[f32], res: u32, u: f32, v: f32) -> f32 {
    if grid.is_empty() || res < 2 {
        return 0.0;
    }
    let max_i = (res - 1) as f32;
    let fx = u.clamp(0.0, 1.0) * max_i;
    let fy = v.clamp(0.0, 1.0) * max_i;
    let x0 = (fx.floor() as u32).min(res - 1);
    let y0 = (fy.floor() as u32).min(res - 1);
    let x1 = (x0 + 1).min(res - 1);
    let y1 = (y0 + 1).min(res - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;

    let h00 = grid[(y0 * res + x0) as usize];
    let h10 = grid[(y0 * res + x1) as usize];
    let h01 = grid[(y1 * res + x0) as usize];
    let h11 = grid[(y1 * res + x1) as usize];
    let a = h00 + (h10 - h00) * tx;
    let b = h01 + (h11 - h01) * tx;
    a + (b - a) * ty
}

#[derive(Clone, Copy, Debug)]
pub struct BrushOptions {
    pub symmetry: BrushSymmetry,
    pub target_height: f32,
    pub ramp_start: Option<([f32; 2], f32)>,
    pub min_height_lock: f32,
    pub max_height_lock: f32,
    pub max_slope_lock_deg: f32,
    pub seed: u32,
}

impl Default for BrushOptions {
    fn default() -> Self {
        Self {
            symmetry: BrushSymmetry::None,
            target_height: 0.4,
            ramp_start: None,
            min_height_lock: -1.0,
            max_height_lock: 2.0,
            max_slope_lock_deg: 90.0,
            seed: 42,
        }
    }
}

fn symmetry_uvs(uv: [f32; 2], sym: BrushSymmetry) -> Vec<[f32; 2]> {
    match sym {
        BrushSymmetry::None => vec![uv],
        BrushSymmetry::MirrorX => vec![uv, [1.0 - uv[0], uv[1]]],
        BrushSymmetry::MirrorZ => vec![uv, [uv[0], 1.0 - uv[1]]],
        BrushSymmetry::MirrorXZ => vec![
            uv,
            [1.0 - uv[0], uv[1]],
            [uv[0], 1.0 - uv[1]],
            [1.0 - uv[0], 1.0 - uv[1]],
        ],
        BrushSymmetry::Radial4 => {
            let dx = uv[0] - 0.5;
            let dy = uv[1] - 0.5;
            vec![
                uv,
                [0.5 - dy, 0.5 + dx],
                [0.5 - dx, 0.5 - dy],
                [0.5 + dy, 0.5 - dx],
            ]
        }
    }
}

fn brush_hash(x: i32, y: i32, seed: u32) -> f32 {
    let mut z = (x as u32).wrapping_mul(374761393)
        ^ (y as u32).wrapping_mul(668265263)
        ^ seed.wrapping_mul(1274126177);
    z = (z ^ (z >> 13)).wrapping_mul(1274126177);
    ((z ^ (z >> 16)) & 0xffff) as f32 / 65535.0
}

#[allow(clippy::too_many_arguments)]
pub fn apply_sculpt_dab(
    grid: &mut [f32],
    grid_res: u32,
    uv: [f32; 2],
    brush: BrushKind,
    radius: f32,
    falloff: f32,
    strength: f32,
    flatten_target: f32,
    clamp_01: bool,
) -> bool {
    apply_sculpt_dab_ex(
        grid,
        grid_res,
        uv,
        brush,
        radius,
        falloff,
        strength,
        flatten_target,
        clamp_01,
        BrushOptions::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn apply_sculpt_dab_ex(
    grid: &mut [f32],
    grid_res: u32,
    uv: [f32; 2],
    brush: BrushKind,
    radius: f32,
    falloff: f32,
    strength: f32,
    flatten_target: f32,
    clamp_01: bool,
    opts: BrushOptions,
) -> bool {
    if grid_res < 2 || grid.len() != (grid_res * grid_res) as usize {
        return false;
    }
    let r = radius.clamp(0.005, 0.5);
    let max_i = (grid_res - 1) as i32;
    let r_px = (r * max_i as f32).ceil() as i32;
    let res_usize = grid_res as usize;
    let falloff_pow = 1.0 + falloff.clamp(0.0, 1.0) * 2.5;
    let needs_snapshot = matches!(
        brush,
        BrushKind::Smooth | BrushKind::Pinch | BrushKind::LiveErosion
    );
    let slope_lock = opts.max_slope_lock_deg.clamp(5.0, 90.0);
    let h_lo = opts.min_height_lock.min(opts.max_height_lock);
    let h_hi = opts.min_height_lock.max(opts.max_height_lock);

    let mut modified = false;
    for center_uv in symmetry_uvs(uv, opts.symmetry) {
        let cx = center_uv[0] * max_i as f32;
        let cy = center_uv[1] * max_i as f32;
        let x0 = (cx.floor() as i32 - r_px).clamp(0, max_i);
        let x1 = (cx.ceil() as i32 + r_px).clamp(0, max_i);
        let y0 = (cy.floor() as i32 - r_px).clamp(0, max_i);
        let y1 = (cy.ceil() as i32 + r_px).clamp(0, max_i);
        if x0 > x1 || y0 > y1 {
            continue;
        }

        let snapshot = if needs_snapshot || slope_lock < 89.5 {
            grid.to_vec()
        } else {
            Vec::new()
        };

        for y in y0..=y1 {
            let py = y as f32 / max_i as f32;
            for x in x0..=x1 {
                let px = x as f32 / max_i as f32;
                let dx = px - center_uv[0];
                let dy = py - center_uv[1];
                let dist = (dx * dx + dy * dy).sqrt();
                if dist > r {
                    continue;
                }
                let t = (dist / r).clamp(0.0, 1.0);
                let w = (1.0 - t * t).powf(falloff_pow);
                if w <= 1e-5 {
                    continue;
                }

                let idx = (y as usize) * res_usize + (x as usize);
                let cur = grid[idx];
                if cur < h_lo || cur > h_hi {
                    continue;
                }
                if !snapshot.is_empty() && slope_lock < 89.5 {
                    let xl = (x - 1).max(0) as usize;
                    let xr = (x + 1).min(max_i) as usize;
                    let yd = (y - 1).max(0) as usize;
                    let yu = (y + 1).min(max_i) as usize;
                    let gx = (snapshot[(y as usize) * res_usize + xr]
                        - snapshot[(y as usize) * res_usize + xl])
                        * (grid_res as f32)
                        * 0.5;
                    let gy = (snapshot[yu * res_usize + (x as usize)]
                        - snapshot[yd * res_usize + (x as usize)])
                        * (grid_res as f32)
                        * 0.5;
                    if (gx * gx + gy * gy).sqrt().atan().to_degrees() > slope_lock {
                        continue;
                    }
                }

                let next = match brush {
                    BrushKind::Raise => cur + strength * 0.08 * w,
                    BrushKind::Lower => cur - strength * 0.08 * w,
                    BrushKind::Erase => cur * (1.0 - (strength * 0.35 * w).clamp(0.0, 1.0)),
                    BrushKind::Flatten => {
                        let k = (strength * 0.45 * w).clamp(0.0, 1.0);
                        cur + (flatten_target - cur) * k
                    }
                    BrushKind::SetHeight => {
                        let k = (strength * 0.5 * w).clamp(0.0, 1.0);
                        cur + (opts.target_height - cur) * k
                    }
                    BrushKind::Ramp => {
                        let target = if let Some((s_uv, s_h)) = opts.ramp_start {
                            let sx = center_uv[0] - s_uv[0];
                            let sy = center_uv[1] - s_uv[1];
                            let seg2 = (sx * sx + sy * sy).max(1e-6);
                            let u_proj = (((px - s_uv[0]) * sx + (py - s_uv[1]) * sy) / seg2)
                                .clamp(0.0, 1.0);
                            s_h + (flatten_target - s_h) * u_proj
                        } else {
                            flatten_target
                        };
                        let k = (strength * 0.45 * w).clamp(0.0, 1.0);
                        cur + (target - cur) * k
                    }
                    BrushKind::Terrace => {
                        let steps = 8.0f32;
                        let scaled = cur * steps;
                        let terraced = (scaled.floor() + (scaled - scaled.floor()).powi(3)) / steps;
                        let k = (strength * 0.6 * w).clamp(0.0, 1.0);
                        cur + (terraced - cur) * k
                    }
                    BrushKind::Noise => {
                        let n = brush_hash(x, y, opts.seed) * 2.0 - 1.0;
                        cur + n * strength * 0.06 * w
                    }
                    BrushKind::Stamp => {
                        let ridge = (1.0 - (t * 1.4).min(1.0)).powf(0.8);
                        cur + strength * 0.14 * ridge
                    }
                    BrushKind::LiveErosion => {
                        let xl = (x - 1).max(0) as usize;
                        let xr = (x + 1).min(max_i) as usize;
                        let yd = (y - 1).max(0) as usize;
                        let yu = (y + 1).min(max_i) as usize;
                        let min_n = snapshot[(y as usize) * res_usize + xl]
                            .min(snapshot[(y as usize) * res_usize + xr])
                            .min(snapshot[yd * res_usize + (x as usize)])
                            .min(snapshot[yu * res_usize + (x as usize)]);
                        let avg_n = (snapshot[(y as usize) * res_usize + xl]
                            + snapshot[(y as usize) * res_usize + xr]
                            + snapshot[yd * res_usize + (x as usize)]
                            + snapshot[yu * res_usize + (x as usize)])
                            * 0.25;
                        let carved = snapshot[idx] * 0.65 + min_n * 0.25 + avg_n * 0.10;
                        let k = (strength * 0.45 * w).clamp(0.0, 1.0);
                        snapshot[idx] + (carved - snapshot[idx]) * k
                    }
                    BrushKind::Smooth => {
                        let xl = (x - 1).max(0) as usize;
                        let xr = (x + 1).min(max_i) as usize;
                        let yd = (y - 1).max(0) as usize;
                        let yu = (y + 1).min(max_i) as usize;
                        let avg = (snapshot[(y as usize) * res_usize + xl]
                            + snapshot[(y as usize) * res_usize + xr]
                            + snapshot[yd * res_usize + (x as usize)]
                            + snapshot[yu * res_usize + (x as usize)])
                            * 0.25;
                        let k = (strength * 0.55 * w).clamp(0.0, 1.0);
                        snapshot[idx] + (avg - snapshot[idx]) * k
                    }
                    BrushKind::Pinch => {
                        let k = (strength * 0.20 * w).clamp(0.0, 0.8);
                        let su = (px + dx * k).clamp(0.0, 1.0);
                        let sv = (py + dy * k).clamp(0.0, 1.0);
                        sample_grid_bilinear(&snapshot, grid_res, su, sv)
                    }
                };

                let clamped = if clamp_01 {
                    next.clamp(0.0, 1.0)
                } else {
                    next.clamp(h_lo.max(-2.0), h_hi.min(2.0))
                };
                if (clamped - cur).abs() > 1e-7 {
                    grid[idx] = clamped;
                    modified = true;
                }
            }
        }
    }

    modified
}

fn catmull_rom(p0: [f32; 2], p1: [f32; 2], p2: [f32; 2], p3: [f32; 2], t: f32) -> [f32; 2] {
    let t2 = t * t;
    let t3 = t2 * t;
    let eval = |a: f32, b: f32, c: f32, d: f32| -> f32 {
        0.5 * ((2.0 * b)
            + (-a + c) * t
            + (2.0 * a - 5.0 * b + 4.0 * c - d) * t2
            + (-a + 3.0 * b - 3.0 * c + d) * t3)
    };
    [
        eval(p0[0], p1[0], p2[0], p3[0]).clamp(0.0, 1.0),
        eval(p0[1], p1[1], p2[1], p3[1]).clamp(0.0, 1.0),
    ]
}

pub fn subdivide_spline_points(points: &[[f32; 2]], smoothness: u32) -> Vec<[f32; 2]> {
    if points.len() < 2 {
        return points.to_vec();
    }
    let steps = smoothness.clamp(2, 24);
    let n = points.len();
    let mut out = Vec::new();

    for i in 0..(n - 1) {
        let p0 = points[i.saturating_sub(1)];
        let p1 = points[i];
        let p2 = points[i + 1];
        let p3 = points[(i + 2).min(n - 1)];

        for s in 0..steps {
            let t = s as f32 / steps as f32;
            out.push(catmull_rom(p0, p1, p2, p3, t));
        }
    }
    out.push(*points.last().unwrap());
    if out.len() > 129 {
        // Keep max 128 segments
        let step = out.len() as f32 / 129.0;
        let mut reduced = Vec::with_capacity(129);
        for i in 0..128 {
            reduced.push(out[((i as f32) * step) as usize]);
        }
        reduced.push(*out.last().unwrap());
        return reduced;
    }
    out
}

pub fn build_spline_segments(
    points: &[[f32; 2]],
    smoothness: u32,
    base_heights: Option<(&[f32], u32)>,
) -> Vec<SplineSegment> {
    let poly = subdivide_spline_points(points, smoothness);
    if poly.len() < 2 {
        return Vec::new();
    }

    let mut heights: Vec<f32> = poly
        .iter()
        .map(|pt| match base_heights {
            Some((grid, res)) => sample_grid_bilinear(grid, res, pt[0], pt[1]),
            None => 0.25,
        })
        .collect();

    // 3-pass smoothing along spline profile so road elevations grade smoothly
    if heights.len() >= 3 {
        for _ in 0..3 {
            let prev = heights.clone();
            for i in 1..(heights.len() - 1) {
                heights[i] = prev[i - 1] * 0.25 + prev[i] * 0.5 + prev[i + 1] * 0.25;
            }
        }
    }

    poly.windows(2)
        .zip(heights.windows(2))
        .map(|(pts, hs)| SplineSegment {
            a: pts[0],
            b: pts[1],
            ha: hs[0],
            hb: hs[1],
            _pad: [0.0, 0.0],
        })
        .collect()
}
