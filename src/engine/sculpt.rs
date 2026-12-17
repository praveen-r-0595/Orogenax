use bytemuck::{Pod, Zeroable};

use crate::graph::node::BrushKind;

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
    if grid_res < 2 || grid.len() != (grid_res * grid_res) as usize {
        return false;
    }
    let r = radius.clamp(0.005, 0.5);
    let max_i = (grid_res - 1) as i32;
    let cx = uv[0] * max_i as f32;
    let cy = uv[1] * max_i as f32;
    let r_px = (r * max_i as f32).ceil() as i32;

    let x0 = (cx.floor() as i32 - r_px).clamp(0, max_i);
    let x1 = (cx.ceil() as i32 + r_px).clamp(0, max_i);
    let y0 = (cy.floor() as i32 - r_px).clamp(0, max_i);
    let y1 = (cy.ceil() as i32 + r_px).clamp(0, max_i);

    if x0 > x1 || y0 > y1 {
        return false;
    }

    let needs_snapshot = matches!(brush, BrushKind::Smooth | BrushKind::Pinch);
    let snapshot = if needs_snapshot {
        grid.to_vec()
    } else {
        Vec::new()
    };

    let res_usize = grid_res as usize;
    let falloff_pow = 1.0 + falloff.clamp(0.0, 1.0) * 2.5;
    let mut modified = false;

    for y in y0..=y1 {
        let py = y as f32 / max_i as f32;
        for x in x0..=x1 {
            let px = x as f32 / max_i as f32;
            let dx = px - uv[0];
            let dy = py - uv[1];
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
            let next = match brush {
                BrushKind::Raise => cur + strength * 0.08 * w,
                BrushKind::Lower => cur - strength * 0.08 * w,
                BrushKind::Erase => cur * (1.0 - (strength * 0.35 * w).clamp(0.0, 1.0)),
                BrushKind::Flatten => {
                    let k = (strength * 0.45 * w).clamp(0.0, 1.0);
                    cur + (flatten_target - cur) * k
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
                next.clamp(-2.0, 2.0)
            };
            if (clamped - cur).abs() > 1e-7 {
                grid[idx] = clamped;
                modified = true;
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
