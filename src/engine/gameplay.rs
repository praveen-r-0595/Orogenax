use rayon::prelude::*;

use crate::core::WorldBounds;
use crate::engine::hydrology::enforce_monotonic_downhill;
use crate::engine::sculpt::sample_grid_bilinear;
use crate::graph::node::{PoiBlendMode, SplineCurveMode, SplineKind, SplinePointAttr};

#[derive(Clone, Debug)]
pub struct SplineEvalOutput {
    pub height: Vec<f32>,
    pub mask: Vec<f32>,
    pub distance: Vec<f32>,
    pub shoulder_or_waterfall: Vec<f32>,
    pub exclusion_or_water_surface: Vec<f32>,
    pub flow_rgba: Vec<u32>,
    pub centerline_heights: Vec<f32>,
}

#[derive(Clone, Copy, Debug)]
pub struct WalkabilityReport {
    pub walkable_pct: f32,
    pub steep_pct: f32,
    pub cliff_pct: f32,
    pub max_slope_deg: f32,
}

#[derive(Clone, Debug)]
pub struct SightlineResult {
    pub profile: Vec<(f32, f32)>,
    pub distance_m: f32,
    pub max_grade_pct: f32,
    pub visible: bool,
    pub first_occluder_t: Option<f32>,
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn value_noise_2d(u: f32, v: f32, seed: u32) -> f32 {
    let x = u * 32.0;
    let y = v * 32.0;
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = x - ix as f32;
    let fy = y - iy as f32;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let h = |gx: i32, gy: i32| -> f32 {
        let mut z = (gx as u32).wrapping_mul(374761393)
            ^ (gy as u32).wrapping_mul(668265263)
            ^ seed.wrapping_mul(1274126177);
        z = (z ^ (z >> 13)).wrapping_mul(1274126177);
        ((z ^ (z >> 16)) & 0xffff) as f32 / 65535.0
    };
    let a = h(ix, iy);
    let b = h(ix + 1, iy);
    let c = h(ix, iy + 1);
    let d = h(ix + 1, iy + 1);
    (a + (b - a) * ux) + ((c + (d - c) * ux) - (a + (b - a) * ux)) * uy
}

fn lerp_attr(a: SplinePointAttr, b: SplinePointAttr, t: f32) -> SplinePointAttr {
    SplinePointAttr {
        width_mul: a.width_mul + (b.width_mul - a.width_mul) * t,
        falloff_mul: a.falloff_mul + (b.falloff_mul - a.falloff_mul) * t,
        height_offset: a.height_offset + (b.height_offset - a.height_offset) * t,
        banking_deg: a.banking_deg + (b.banking_deg - a.banking_deg) * t,
        layer_tag: if t < 0.5 { a.layer_tag } else { b.layer_tag },
    }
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

fn eval_cubic_bezier(p0: [f32; 2], c1: [f32; 2], c2: [f32; 2], p3: [f32; 2], t: f32) -> [f32; 2] {
    let u = 1.0 - t;
    let u2 = u * u;
    let t2 = t * t;
    let b0 = u2 * u;
    let b1 = 3.0 * u2 * t;
    let b2 = 3.0 * u * t2;
    let b3 = t2 * t;
    [
        (p0[0] * b0 + c1[0] * b1 + c2[0] * b2 + p3[0] * b3).clamp(0.0, 1.0),
        (p0[1] * b0 + c1[1] * b1 + c2[1] * b2 + p3[1] * b3).clamp(0.0, 1.0),
    ]
}

/// Subdivide open or closed `CatmullRom` or `CubicBezier` splines with per-point attributes.
pub fn subdivide_spline_curve(
    points: &[[f32; 2]],
    attrs: &[SplinePointAttr],
    mode: SplineCurveMode,
    closed: bool,
    smoothness: u32,
) -> Vec<([f32; 2], SplinePointAttr)> {
    let n = points.len();
    if n < 2 {
        return points
            .iter()
            .enumerate()
            .map(|(i, &p)| (p, attrs.get(i).copied().unwrap_or_default()))
            .collect();
    }
    let steps = smoothness.clamp(2, 24) as usize;
    let attr_at = |idx: usize| attrs.get(idx).copied().unwrap_or_default();
    let mut out = Vec::new();
    let seg_count = if closed { n } else { n - 1 };

    for i in 0..seg_count {
        let idx0 = if closed {
            (i + n - 1) % n
        } else {
            i.saturating_sub(1)
        };
        let idx1 = i % n;
        let idx2 = if closed { (i + 1) % n } else { (i + 1).min(n - 1) };
        let idx3 = if closed { (i + 2) % n } else { (i + 2).min(n - 1) };

        let p0 = points[idx0];
        let p1 = points[idx1];
        let p2 = points[idx2];
        let p3 = points[idx3];
        let a1 = attr_at(idx1);
        let a2 = attr_at(idx2);

        // Derive automatic C1 Bezier handles from Catmull-Rom tangents
        let c1 = [p1[0] + (p2[0] - p0[0]) / 6.0, p1[1] + (p2[1] - p0[1]) / 6.0];
        let c2 = [p2[0] - (p3[0] - p1[0]) / 6.0, p2[1] - (p3[1] - p1[1]) / 6.0];

        for s in 0..steps {
            let t = s as f32 / steps as f32;
            let pt = match mode {
                SplineCurveMode::CatmullRom => catmull_rom(p0, p1, p2, p3, t),
                SplineCurveMode::CubicBezier => eval_cubic_bezier(p1, c1, c2, p2, t),
            };
            out.push((pt, lerp_attr(a1, a2, t)));
        }
    }
    let last_idx = if closed { 0 } else { n - 1 };
    out.push((points[last_idx], attr_at(last_idx)));

    if out.len() > 160 {
        let step = out.len() as f32 / 160.0;
        let mut reduced = Vec::with_capacity(160);
        for i in 0..159 {
            reduced.push(out[((i as f32) * step) as usize]);
        }
        reduced.push(*out.last().unwrap());
        return reduced;
    }
    out
}

/// Evaluate Road (grade clamping, turn banking, cut/fill, shoulder & exclusion masks)
/// or River (strict monotonic downhill, waterfall detection, floodplain, water surface, flow map).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_spline_node(
    base: Option<&[f32]>,
    res: u32,
    kind: SplineKind,
    curve_mode: SplineCurveMode,
    closed: bool,
    points: &[[f32; 2]],
    point_attrs: &[SplinePointAttr],
    width: f32,
    falloff: f32,
    depth: f32,
    smoothness: u32,
    max_grade_deg: f32,
    banking_deg: f32,
    bank_slope: f32,
    floodplain_width: f32,
    shoulder_noise: f32,
    bounds: &WorldBounds,
) -> SplineEvalOutput {
    let n = res as usize;
    let total = n * n;
    let base_h: Vec<f32> = match base {
        Some(b) if b.len() == total => b.to_vec(),
        _ => vec![0.25; total],
    };

    let curve = subdivide_spline_curve(points, point_attrs, curve_mode, closed, smoothness);
    if curve.len() < 2 {
        return SplineEvalOutput {
            height: base_h.clone(),
            mask: vec![0.0; total],
            distance: vec![0.0; total],
            shoulder_or_waterfall: vec![0.0; total],
            exclusion_or_water_surface: if matches!(kind, SplineKind::River) {
                base_h
            } else {
                vec![0.0; total]
            },
            flow_rgba: vec![u32::from_le_bytes([128, 128, 0, 255]); total],
            centerline_heights: Vec::new(),
        };
    }

    // Sample terrain elevation along polyline + add per-point height offsets
    let mut centerline_h: Vec<f32> = curve
        .iter()
        .map(|(uv, attr)| sample_grid_bilinear(&base_h, res, uv[0], uv[1]) + attr.height_offset)
        .collect();

    // Smooth elevation profile
    if centerline_h.len() >= 3 {
        for _ in 0..4 {
            let prev = centerline_h.clone();
            for i in 1..(centerline_h.len() - 1) {
                centerline_h[i] = prev[i - 1] * 0.25 + prev[i] * 0.5 + prev[i + 1] * 0.25;
            }
        }
    }

    // Precompute segment geometry & curvature banking
    let h_range = bounds.elevation_range_m().max(1.0);
    let max_grade_tan = max_grade_deg.clamp(1.0, 60.0).to_radians().tan();
    if matches!(kind, SplineKind::Road) {
        // Forward + backward grade clamping in meters -> normalized height
        for _ in 0..6 {
            for i in 1..curve.len() {
                let dx_m = (curve[i].0[0] - curve[i - 1].0[0]) * bounds.size_xz_m[0];
                let dz_m = (curve[i].0[1] - curve[i - 1].0[1]) * bounds.size_xz_m[1];
                let ds_m = (dx_m * dx_m + dz_m * dz_m).sqrt().max(0.01);
                let max_dh = ds_m * max_grade_tan / h_range;
                let diff = centerline_h[i] - centerline_h[i - 1];
                if diff.abs() > max_dh {
                    centerline_h[i] = centerline_h[i - 1] + diff.signum() * max_dh;
                }
            }
            for i in (1..curve.len()).rev() {
                let dx_m = (curve[i].0[0] - curve[i - 1].0[0]) * bounds.size_xz_m[0];
                let dz_m = (curve[i].0[1] - curve[i - 1].0[1]) * bounds.size_xz_m[1];
                let ds_m = (dx_m * dx_m + dz_m * dz_m).sqrt().max(0.01);
                let max_dh = ds_m * max_grade_tan / h_range;
                let diff = centerline_h[i - 1] - centerline_h[i];
                if diff.abs() > max_dh {
                    centerline_h[i - 1] = centerline_h[i] + diff.signum() * max_dh;
                }
            }
        }
    } else {
        // River: enforce strictly monotonic downhill flow
        enforce_monotonic_downhill(&mut centerline_h);
    }

    // Build segment descriptors with signed turn curvature & segment steepness
    struct Seg<'a> {
        a: [f32; 2],
        b: [f32; 2],
        ha: f32,
        hb: f32,
        attr_a: SplinePointAttr,
        attr_b: SplinePointAttr,
        dir: [f32; 2],
        turn_bank_tan: f32,
        is_waterfall: f32,
        _p: &'a [f32; 2],
    }

    let mut segs = Vec::with_capacity(curve.len() - 1);
    for i in 0..(curve.len() - 1) {
        let a = curve[i].0;
        let b = curve[i + 1].0;
        let ab = [b[0] - a[0], b[1] - a[1]];
        let len = (ab[0] * ab[0] + ab[1] * ab[1]).sqrt().max(1e-6);
        let dir = [ab[0] / len, ab[1] / len];

        let next_dir = if i + 2 < curve.len() {
            let c = curve[i + 2].0;
            let bc = [c[0] - b[0], c[1] - b[1]];
            let bl = (bc[0] * bc[0] + bc[1] * bc[1]).sqrt().max(1e-6);
            [bc[0] / bl, bc[1] / bl]
        } else {
            dir
        };
        let cross = dir[0] * next_dir[1] - dir[1] * next_dir[0];
        let per_pt_bank = (curve[i].1.banking_deg + curve[i + 1].1.banking_deg) * 0.5;
        let bank_rad = (per_pt_bank + cross.clamp(-1.0, 1.0) * banking_deg).to_radians();

        let dx_m = ab[0] * bounds.size_xz_m[0];
        let dz_m = ab[1] * bounds.size_xz_m[1];
        let ds_m = (dx_m * dx_m + dz_m * dz_m).sqrt().max(0.01);
        let drop_m = (centerline_h[i] - centerline_h[i + 1]).max(0.0) * h_range;
        let slope_deg = (drop_m / ds_m).atan().to_degrees();
        let is_waterfall = smoothstep(14.0, 28.0, slope_deg);

        segs.push(Seg {
            a,
            b,
            ha: centerline_h[i],
            hb: centerline_h[i + 1],
            attr_a: curve[i].1,
            attr_b: curve[i + 1].1,
            dir,
            turn_bank_tan: bank_rad.tan(),
            is_waterfall,
            _p: &curve[i].0,
        });
    }

    let base_w = width.max(0.002);
    let base_f = falloff.max(0.002);
    let fp_w = floodplain_width.max(0.0);
    let b_slope = bank_slope.clamp(0.4, 3.0);
    let denom = (n.saturating_sub(1)).max(1) as f32;

    let rows: Vec<_> = (0..n)
        .into_par_iter()
        .map(|y| {
            let v = y as f32 / denom;
            let mut r_h = vec![0.0f32; n];
            let mut r_m = vec![0.0f32; n];
            let mut r_d = vec![0.0f32; n];
            let mut r_sw = vec![0.0f32; n];
            let mut r_ew = vec![0.0f32; n];
            let mut r_fl = vec![0u32; n];

            for x in 0..n {
                let u = x as f32 / denom;
                let bh = base_h[y * n + x];
                let mut best_d2 = f32::INFINITY;
                let mut best_h = bh;
                let mut best_w = base_w;
                let mut best_f = base_f;
                let mut best_dir = [1.0f32, 0.0];
                let mut best_signed_lat = 0.0f32;
                let mut best_bank = 0.0f32;
                let mut best_wf = 0.0f32;

                for seg in &segs {
                    let abx = seg.b[0] - seg.a[0];
                    let aby = seg.b[1] - seg.a[1];
                    let seg_len2 = (abx * abx + aby * aby).max(1e-9);
                    let t = (((u - seg.a[0]) * abx + (v - seg.a[1]) * aby) / seg_len2)
                        .clamp(0.0, 1.0);
                    let cx = seg.a[0] + abx * t;
                    let cy = seg.a[1] + aby * t;
                    let dx = u - cx;
                    let dy = v - cy;
                    let d2 = dx * dx + dy * dy;
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_h = seg.ha + (seg.hb - seg.ha) * t;
                        let wm = seg.attr_a.width_mul + (seg.attr_b.width_mul - seg.attr_a.width_mul) * t;
                        let fm = seg.attr_a.falloff_mul + (seg.attr_b.falloff_mul - seg.attr_a.falloff_mul) * t;
                        best_w = (base_w * wm).max(0.002);
                        best_f = (base_f * fm).max(0.002);
                        best_dir = seg.dir;
                        // Signed lateral offset along left-normal (-dir.y, dir.x)
                        best_signed_lat = dx * (-seg.dir[1]) + dy * seg.dir[0];
                        best_bank = seg.turn_bank_tan;
                        best_wf = seg.is_waterfall;
                    }
                }

                let d = best_d2.sqrt();
                let nz = (value_noise_2d(u, v, 313) - 0.5) * shoulder_noise.clamp(0.0, 1.0) * best_f * 0.45;
                let d_jit = (d + nz).max(0.0);

                let mask = 1.0 - smoothstep(best_w * 0.75, best_w + best_f * 0.35, d_jit);
                let dist_field = (1.0 - d / (best_w + best_f + fp_w)).clamp(0.0, 1.0);

                let (out_h, sw_val, ew_val) = match kind {
                    SplineKind::Road => {
                        let road_core = 1.0 - smoothstep(best_w * 0.85, best_w, d);
                        let emb_blend = 1.0 - smoothstep(best_w, best_w + best_f, d_jit);
                        let bank_delta = (best_signed_lat / best_w.max(1e-4)).clamp(-1.5, 1.5)
                            * best_bank
                            * best_w
                            * 0.5;
                        let target_h = best_h + bank_delta;
                        let strength = (depth * 4.0 + 0.35).clamp(0.0, 1.0);
                        let graded_h = (bh + (target_h - bh) * emb_blend * strength).clamp(-2.0, 4.0);
                        let shoulder = (emb_blend - road_core).clamp(0.0, 1.0);
                        let exclusion = (road_core + shoulder * 0.75).clamp(0.0, 1.0);
                        (graded_h, shoulder, exclusion)
                    }
                    SplineKind::River => {
                        let channel_t = 1.0 - smoothstep(0.0, best_w + best_f * 0.65, d_jit);
                        let flood_t = 1.0 - smoothstep(best_w, best_w + best_f + fp_w, d_jit);
                        let channel_profile = channel_t.powf(b_slope);
                        let target_bed = best_h - channel_profile * depth.max(0.02);
                        let bank_h = bh + (best_h - depth * 0.15 - bh) * flood_t * 0.45;
                        let carved_h = (bank_h + (target_bed - bank_h) * channel_profile).clamp(-2.0, 4.0);
                        let water_surf = if channel_t > 0.05 {
                            best_h
                        } else {
                            carved_h
                        };
                        let wf_mask = (best_wf * mask).clamp(0.0, 1.0);
                        (carved_h, wf_mask, water_surf)
                    }
                };

                let flow_u = (0.5 + 0.5 * best_dir[0] * mask).clamp(0.0, 1.0);
                let flow_v = (0.5 + 0.5 * best_dir[1] * mask).clamp(0.0, 1.0);
                let spd = if matches!(kind, SplineKind::River) {
                    (mask * (0.45 + 0.55 * sw_val)).clamp(0.0, 1.0)
                } else {
                    mask
                };

                r_h[x] = out_h;
                r_m[x] = mask.clamp(0.0, 1.0);
                r_d[x] = dist_field;
                r_sw[x] = sw_val;
                r_ew[x] = ew_val;
                r_fl[x] = u32::from_le_bytes([
                    (flow_u * 255.0).round() as u8,
                    (flow_v * 255.0).round() as u8,
                    (spd * 255.0).round() as u8,
                    255,
                ]);
            }
            (r_h, r_m, r_d, r_sw, r_ew, r_fl)
        })
        .collect();

    let mut out = SplineEvalOutput {
        height: Vec::with_capacity(total),
        mask: Vec::with_capacity(total),
        distance: Vec::with_capacity(total),
        shoulder_or_waterfall: Vec::with_capacity(total),
        exclusion_or_water_surface: Vec::with_capacity(total),
        flow_rgba: Vec::with_capacity(total),
        centerline_heights: centerline_h,
    };
    for (rh, rm, rd, rsw, rew, rfl) in rows {
        out.height.extend_from_slice(&rh);
        out.mask.extend_from_slice(&rm);
        out.distance.extend_from_slice(&rd);
        out.shoulder_or_waterfall.extend_from_slice(&rsw);
        out.exclusion_or_water_surface.extend_from_slice(&rew);
        out.flow_rgba.extend_from_slice(&rfl);
    }
    out
}

/// Export spline world-space centerline geometry as compact JSON for game-engine road/river meshes.
pub fn export_spline_json(
    points: &[[f32; 2]],
    centerline_heights: &[f32],
    width: f32,
    kind: SplineKind,
    bounds: &WorldBounds,
) -> String {
    let mut entries = Vec::with_capacity(points.len().min(centerline_heights.len().max(1)));
    let w_m = width * bounds.size_xz_m[0];
    for (i, pt) in points.iter().enumerate() {
        let h_norm = centerline_heights.get(i).copied().unwrap_or(0.25);
        entries.push(serde_json::json!({
            "x_m": bounds.origin_xz_m[0] + pt[0] * bounds.size_xz_m[0],
            "y_m": bounds.min_y_m + h_norm * bounds.elevation_range_m(),
            "z_m": bounds.origin_xz_m[1] + pt[1] * bounds.size_xz_m[1],
            "width_m": w_m,
        }));
    }
    serde_json::to_string_pretty(&serde_json::json!({
        "kind": match kind { SplineKind::Road => "Road", SplineKind::River => "River" },
        "points": entries,
    }))
    .unwrap_or_default()
}

fn dist_to_segment(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let abx = bx - ax;
    let aby = by - ay;
    let len2 = (abx * abx + aby * aby).max(1e-9);
    let t = (((px - ax) * abx + (py - ay) * aby) / len2).clamp(0.0, 1.0);
    let dx = px - (ax + abx * t);
    let dy = py - (ay + aby * t);
    (dx * dx + dy * dy).sqrt()
}

fn polygon_signed_distance(u: f32, v: f32, verts: &[[f32; 2]]) -> f32 {
    if verts.len() < 3 {
        return 1.0;
    }
    let mut inside = false;
    let mut min_d = f32::INFINITY;
    let n = verts.len();
    for i in 0..n {
        let a = verts[i];
        let b = verts[(i + 1) % n];
        min_d = min_d.min(dist_to_segment(u, v, a[0], a[1], b[0], b[1]));
        let cond = ((a[1] > v) != (b[1] > v))
            && (u < (b[0] - a[0]) * (v - a[1]) / (b[1] - a[1] + 1e-9) + a[0]);
        if cond {
            inside = !inside;
        }
    }
    if inside {
        -min_d
    } else {
        min_d
    }
}

/// Evaluate a POI grading pad zone (`FlattenAverage`/`Min`/`Max`/`Explicit`, Plateau, SmoothInterior).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_poi_zone(
    base: Option<&[f32]>,
    res: usize,
    shape_radial: bool,
    center: [f32; 2],
    radius: f32,
    vertices: &[[f32; 2]],
    blend_mode: PoiBlendMode,
    target_height: f32,
    falloff: f32,
    noise_breakup: f32,
    seed: u32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let total = res * res;
    let base_h: Vec<f32> = match base {
        Some(b) if b.len() == total => b.to_vec(),
        _ => vec![0.25; total],
    };
    let denom = (res.saturating_sub(1)).max(1) as f32;
    let rad = radius.max(0.01);
    let fall = falloff.max(0.005);

    // Pre-pass: compute interior statistics for Average/Min/Max modes + SDF
    let mut sdfs = vec![0.0f32; total];
    let mut sum_in = 0.0f64;
    let mut cnt_in = 0usize;
    let mut min_in = f32::INFINITY;
    let mut max_in = f32::NEG_INFINITY;

    for y in 0..res {
        let v = y as f32 / denom;
        for x in 0..res {
            let u = x as f32 / denom;
            let raw_sd = if shape_radial || vertices.len() < 3 {
                let dx = u - center[0];
                let dy = v - center[1];
                (dx * dx + dy * dy).sqrt() - rad
            } else {
                polygon_signed_distance(u, v, vertices)
            };
            let n_pert = (value_noise_2d(u, v, seed) - 0.5) * noise_breakup.clamp(0.0, 1.0) * fall;
            let sd = raw_sd + n_pert;
            let idx = y * res + x;
            sdfs[idx] = sd;
            if sd <= 0.0 {
                let h = base_h[idx];
                sum_in += h as f64;
                cnt_in += 1;
                min_in = min_in.min(h);
                max_in = max_in.max(h);
            }
        }
    }

    let resolved_target = match blend_mode {
        PoiBlendMode::FlattenAverage | PoiBlendMode::SmoothInterior => {
            if cnt_in > 0 {
                (sum_in / cnt_in as f64) as f32
            } else {
                target_height
            }
        }
        PoiBlendMode::FlattenMin => {
            if min_in.is_finite() {
                min_in
            } else {
                target_height
            }
        }
        PoiBlendMode::FlattenMax => {
            if max_in.is_finite() {
                max_in
            } else {
                target_height
            }
        }
        PoiBlendMode::FlattenExplicit | PoiBlendMode::RaisePlateau | PoiBlendMode::LowerPlateau => {
            target_height
        }
    };

    let mut out_h = base_h.clone();
    let mut out_mask = vec![0.0f32; total];
    let mut out_dist = vec![0.0f32; total];
    for idx in 0..total {
        let sd = sdfs[idx];
        let w = (1.0 - smoothstep(0.0, fall, sd)).clamp(0.0, 1.0);
        out_mask[idx] = w;
        out_dist[idx] = (1.0 - (sd.max(0.0) / fall)).clamp(0.0, 1.0);
        let bh = base_h[idx];
        out_h[idx] = match blend_mode {
            PoiBlendMode::RaisePlateau => {
                let raised = bh.max(resolved_target);
                bh + (raised - bh) * w
            }
            PoiBlendMode::LowerPlateau => {
                let lowered = bh.min(resolved_target);
                bh + (lowered - bh) * w
            }
            PoiBlendMode::SmoothInterior => bh + (resolved_target - bh) * w * 0.65,
            _ => bh + (resolved_target - bh) * w,
        }
        .clamp(-2.0, 4.0);
    }

    (out_h, out_mask, out_dist)
}

/// Real-time walkability analysis calculating walkable / steep / cliff percentages.
pub fn analyze_walkability(
    heights: &[f32],
    res: usize,
    bounds: &WorldBounds,
    walkable_deg: f32,
    steep_deg: f32,
) -> WalkabilityReport {
    if res < 2 || heights.len() != res * res {
        return WalkabilityReport {
            walkable_pct: 100.0,
            steep_pct: 0.0,
            cliff_pct: 0.0,
            max_slope_deg: 0.0,
        };
    }
    let cell_x = bounds.size_xz_m[0] / (res - 1) as f32;
    let cell_z = bounds.size_xz_m[1] / (res - 1) as f32;
    let h_range = bounds.elevation_range_m().max(1.0);
    let mut walk_cnt = 0usize;
    let mut steep_cnt = 0usize;
    let mut cliff_cnt = 0usize;
    let mut max_deg = 0.0f32;
    let steep_th = steep_deg.max(walkable_deg + 1.0);

    for y in 0..res {
        for x in 0..res {
            let xl = x.saturating_sub(1);
            let xr = (x + 1).min(res - 1);
            let yd = y.saturating_sub(1);
            let yu = (y + 1).min(res - 1);
            let span_x = (xr - xl).max(1) as f32 * cell_x;
            let span_z = (yu - yd).max(1) as f32 * cell_z;
            let dhx = (heights[y * res + xr] - heights[y * res + xl]) * h_range / span_x;
            let dhz = (heights[yu * res + x] - heights[yd * res + x]) * h_range / span_z;
            let deg = (dhx * dhx + dhz * dhz).sqrt().atan().to_degrees();
            max_deg = max_deg.max(deg);
            if deg <= walkable_deg {
                walk_cnt += 1;
            } else if deg <= steep_th {
                steep_cnt += 1;
            } else {
                cliff_cnt += 1;
            }
        }
    }
    let tot = (res * res) as f32;
    WalkabilityReport {
        walkable_pct: walk_cnt as f32 * 100.0 / tot,
        steep_pct: steep_cnt as f32 * 100.0 / tot,
        cliff_pct: cliff_cnt as f32 * 100.0 / tot,
        max_slope_deg: max_deg,
    }
}

/// Interactive 2-Point Elevation Profile & Line-of-Sight evaluator.
pub fn evaluate_sightline(
    heights: &[f32],
    res: usize,
    bounds: &WorldBounds,
    uv_a: [f32; 2],
    uv_b: [f32; 2],
    eye_height_m: f32,
) -> SightlineResult {
    let steps = 64usize;
    let dx_m = (uv_b[0] - uv_a[0]) * bounds.size_xz_m[0];
    let dz_m = (uv_b[1] - uv_a[1]) * bounds.size_xz_m[1];
    let dist_m = (dx_m * dx_m + dz_m * dz_m).sqrt().max(0.01);
    let h_range = bounds.elevation_range_m();

    let mut profile = Vec::with_capacity(steps);
    let sample_h_m = |uv: [f32; 2]| -> f32 {
        if res >= 2 && heights.len() == res * res {
            bounds.min_y_m + sample_grid_bilinear(heights, res as u32, uv[0], uv[1]) * h_range
        } else {
            bounds.min_y_m
        }
    };

    let ha = sample_h_m(uv_a) + eye_height_m;
    let hb = sample_h_m(uv_b) + eye_height_m;
    let mut visible = true;
    let mut first_occluder_t = None;
    let mut max_grade_pct = 0.0f32;
    let mut prev_h = None::<f32>;

    for i in 0..steps {
        let t = i as f32 / (steps - 1) as f32;
        let uv = [
            uv_a[0] + (uv_b[0] - uv_a[0]) * t,
            uv_a[1] + (uv_b[1] - uv_a[1]) * t,
        ];
        let ground_m = sample_h_m(uv);
        profile.push((t * dist_m, ground_m));
        if let Some(ph) = prev_h {
            let seg_m = dist_m / (steps - 1) as f32;
            let grade_pct = ((ground_m - ph).abs() / seg_m) * 100.0;
            max_grade_pct = max_grade_pct.max(grade_pct);
        }
        prev_h = Some(ground_m);
        if i > 0 && i + 1 < steps {
            let ray_m = ha + (hb - ha) * t;
            if ground_m > ray_m {
                visible = false;
                if first_occluder_t.is_none() {
                    first_occluder_t = Some(t);
                }
            }
        }
    }

    SightlineResult {
        profile,
        distance_m: dist_m,
        max_grade_pct,
        visible,
        first_occluder_t,
    }
}

/// 1D squared Euclidean distance transform (Felzenszwalb & Huttenlocher 2012).
fn edt_1d(f: &[f32], n: usize) -> Vec<f32> {
    const INF: f32 = 1e12;
    let mut v = vec![0usize; n];
    let mut z = vec![0.0f32; n + 1];
    let mut d = vec![0.0f32; n];
    let mut k = 0usize;
    v[0] = 0;
    z[0] = -INF;
    z[1] = INF;
    for q in 1..n {
        let mut s;
        loop {
            let r = v[k];
            let num = (f[q] + (q * q) as f32) - (f[r] + (r * r) as f32);
            let den = (2 * (q - r)) as f32;
            s = num / den;
            if s <= z[k] {
                if k == 0 {
                    break;
                }
                k -= 1;
            } else {
                break;
            }
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = INF;
    }
    k = 0;
    for q in 0..n {
        while z[k + 1] < q as f32 {
            k += 1;
        }
        let r = v[k];
        let diff = q as f32 - r as f32;
        d[q] = diff * diff + f[r];
    }
    d
}

fn edt_2d(binary_inside: &[bool], res: usize, target_state: bool) -> Vec<f32> {
    const INF: f32 = 1e12;
    let total = res * res;
    let mut grid = vec![INF; total];
    for i in 0..total {
        if binary_inside[i] == target_state {
            grid[i] = 0.0;
        }
    }
    // Transform columns in parallel
    let mut col_out = vec![0.0f32; total];
    for x in 0..res {
        let col: Vec<f32> = (0..res).map(|y| grid[y * res + x]).collect();
        let dt = edt_1d(&col, res);
        for y in 0..res {
            col_out[y * res + x] = dt[y];
        }
    }
    // Transform rows in parallel
    let rows: Vec<Vec<f32>> = (0..res)
        .into_par_iter()
        .map(|y| {
            let row = &col_out[y * res..(y + 1) * res];
            edt_1d(row, res).into_iter().map(|d2| d2.sqrt()).collect()
        })
        .collect();
    let mut out = Vec::with_capacity(total);
    for r in rows {
        out.extend_from_slice(&r);
    }
    out
}

/// Exact 2D Euclidean Distance Field / SDF node normalized by `max_dist_px`.
pub fn compute_distance_field_sdf(
    mask: &[f32],
    res: usize,
    threshold: f32,
    max_dist_px: f32,
    signed: bool,
    invert: bool,
) -> Vec<f32> {
    let total = res * res;
    if res < 2 || mask.len() != total {
        return vec![0.0; total];
    }
    let inside: Vec<bool> = mask.iter().map(|&v| v >= threshold).collect();
    let d_out = edt_2d(&inside, res, true);
    let max_d = max_dist_px.max(1.0);

    let out: Vec<f32> = if signed {
        let d_in = edt_2d(&inside, res, false);
        (0..total)
            .map(|i| {
                let sd = if inside[i] { -d_in[i] } else { d_out[i] };
                let v = (0.5 + sd / (2.0 * max_d)).clamp(0.0, 1.0);
                if invert { 1.0 - v } else { v }
            })
            .collect()
    } else {
        (0..total)
            .map(|i| {
                let v = (d_out[i] / max_d).clamp(0.0, 1.0);
                if invert { 1.0 - v } else { v }
            })
            .collect()
    };
    out
}

/// Derive `SoilDepth` and `Wetness` simulation masks from terrain height, curvature, and optional flow/deposition.
#[allow(clippy::too_many_arguments)]
pub fn compute_soil_and_wetness(
    heights: &[f32],
    flow: Option<&[f32]>,
    dep: Option<&[f32]>,
    res: usize,
    max_slope_deg: f32,
    flow_weight: f32,
    curvature_weight: f32,
    water_level: f32,
) -> (Vec<f32>, Vec<f32>) {
    let total = res * res;
    if res < 2 || heights.len() != total {
        return (vec![0.0; total], vec![0.0; total]);
    }
    let max_s = max_slope_deg.clamp(5.0, 85.0);
    let grad_scale = res as f32 * 0.25;

    let rows: Vec<(Vec<f32>, Vec<f32>)> = (0..res)
        .into_par_iter()
        .map(|y| {
            let mut r_soil = vec![0.0f32; res];
            let mut r_wet = vec![0.0f32; res];
            let yd = y.saturating_sub(1);
            let yu = (y + 1).min(res - 1);
            for x in 0..res {
                let xl = x.saturating_sub(1);
                let xr = (x + 1).min(res - 1);
                let idx = y * res + x;
                let h = heights[idx];
                let hl = heights[y * res + xl];
                let hr = heights[y * res + xr];
                let hd = heights[yd * res + x];
                let hu = heights[yu * res + x];
                let gx = (hr - hl) * grad_scale;
                let gy = (hu - hd) * grad_scale;
                let slope_deg = (gx * gx + gy * gy).sqrt().atan().to_degrees();
                let flat_factor = (1.0 - slope_deg / max_s).clamp(0.0, 1.0);
                let concavity = ((hl + hr + hd + hu) * 0.25 - h) * 8.0;
                let conc_factor = concavity.clamp(0.0, 1.0);

                let f_val = flow.and_then(|f| f.get(idx).copied()).unwrap_or(0.0).clamp(0.0, 1.0);
                let d_val = dep.and_then(|d| d.get(idx).copied()).unwrap_or(0.0).clamp(0.0, 1.0);

                let soil = (flat_factor * 0.55 + d_val * 0.45 + conc_factor * curvature_weight * 0.25)
                    .clamp(0.0, 1.0);
                let submerged = if h <= water_level + 0.04 {
                    1.0 - smoothstep(water_level - 0.02, water_level + 0.04, h)
                } else {
                    0.0
                };
                let wet = (f_val * flow_weight + submerged + conc_factor * flat_factor * 0.35)
                    .clamp(0.0, 1.0);
                r_soil[x] = soil;
                r_wet[x] = wet;
            }
            (r_soil, r_wet)
        })
        .collect();

    let mut soil = Vec::with_capacity(total);
    let mut wet = Vec::with_capacity(total);
    for (rs, rw) in rows {
        soil.extend_from_slice(&rs);
        wet.extend_from_slice(&rw);
    }
    (soil, wet)
}
