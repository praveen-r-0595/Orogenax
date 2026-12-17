use glam::Vec3;

use crate::engine::sculpt::sample_grid_bilinear;

pub fn raycast_heightfield(
    origin: Vec3,
    dir: Vec3,
    heights: &[f32],
    res: u32,
    height_scale: f32,
) -> Option<([f32; 2], f32)> {
    if heights.is_empty() || res < 2 {
        return None;
    }

    // Intersect ray with terrain bounding box [-1..1, -1.5..2.5, -1..1]
    let min_b = Vec3::new(-1.0, -1.5, -1.0);
    let max_b = Vec3::new(1.0, 2.5, 1.0);

    let mut t_min = 0.05f32;
    let mut t_max = 30.0f32;

    for i in 0..3 {
        let d = dir[i];
        let o = origin[i];
        if d.abs() < 1e-6 {
            if o < min_b[i] || o > max_b[i] {
                return None;
            }
        } else {
            let inv = 1.0 / d;
            let mut t0 = (min_b[i] - o) * inv;
            let mut t1 = (max_b[i] - o) * inv;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            t_min = t_min.max(t0);
            t_max = t_max.min(t1);
            if t_min > t_max {
                return None;
            }
        }
    }

    let steps = 120;
    let dt = (t_max - t_min) / steps as f32;
    let sample_diff = |t: f32| -> (f32, f32, f32, f32) {
        let p = origin + dir * t;
        let u = (p.x * 0.5 + 0.5).clamp(0.0, 1.0);
        let v = (p.z * 0.5 + 0.5).clamp(0.0, 1.0);
        let h = sample_grid_bilinear(heights, res, u, v);
        (p.y - h * height_scale, u, v, h)
    };

    let mut prev_t = t_min;
    let (mut prev_diff, _, _, _) = sample_diff(prev_t);

    for s in 1..=steps {
        let t = t_min + dt * s as f32;
        let (diff, u, v, h) = sample_diff(t);
        if diff <= 0.0 && prev_diff >= 0.0 {
            let mut lo = prev_t;
            let mut hi = t;
            for _ in 0..8 {
                let mid = 0.5 * (lo + hi);
                let (md, _, _, _) = sample_diff(mid);
                if md <= 0.0 {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            let (_, fu, fv, fh) = sample_diff(0.5 * (lo + hi));
            return Some(([fu, fv], fh));
        }
        if s == 1 && diff < 0.0 {
            return Some(([u, v], h));
        }
        prev_t = t;
        prev_diff = diff;
    }

    None
}
