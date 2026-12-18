use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::graph::node::FlowRoutingMode;

#[derive(Copy, Clone)]
struct FloodCell {
    elev: f32,
    idx: usize,
}

impl PartialEq for FloodCell {
    fn eq(&self, other: &Self) -> bool {
        self.elev.to_bits() == other.elev.to_bits() && self.idx == other.idx
    }
}

impl Eq for FloodCell {}

impl Ord for FloodCell {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap: lowest elevation pops first
        other
            .elev
            .total_cmp(&self.elev)
            .then_with(|| self.idx.cmp(&other.idx))
    }
}

impl PartialOrd for FloodCell {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Clone, Debug)]
pub struct HydrologyOutput {
    pub carved_heights: Vec<f32>,
    pub filled_heights: Vec<f32>,
    pub river_mask: Vec<f32>,
    pub lake_depth: Vec<f32>,
    pub water_surface_height: Vec<f32>,
    pub shoreline_mask: Vec<f32>,
    pub flow_velocity_rgba: Vec<[f32; 4]>,
    pub river_polylines: Vec<Vec<[f32; 3]>>,
}

/// Enforces `elevs[i] <= elevs[i - 1]` downstream along an ordered polyline.
pub fn enforce_monotonic_downhill(elevs: &mut [f32]) {
    for i in 1..elevs.len() {
        if elevs[i] > elevs[i - 1] {
            elevs[i] = elevs[i - 1];
        }
    }
}

/// Legacy wrapper for Priority-Flood + D8 drainage returning `(carved_heights, river_mask, lake_depth)`.
pub fn solve_rivers_and_lakes(
    heights: &[f32],
    res: u32,
    river_threshold: f32,
    carve_depth: f32,
    carve_width: u32,
    lake_min_depth: f32,
    max_lake_depth: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let out = solve_hydrology(
        heights,
        res,
        river_threshold,
        carve_depth,
        carve_width,
        lake_min_depth,
        max_lake_depth,
        FlowRoutingMode::D8,
        true,
    );
    (out.carved_heights, out.river_mask, out.lake_depth)
}

/// Full hydrology & automatic river network solver:
/// - Priority-Flood depression filling (Barnes et al. 2014) when `fill_pits` is enabled
/// - D8 or Tarboton D-Infinity (`DInfinity`) flow routing + drainage accumulation
/// - Catchment-scaled river carving + extracted downhill polylines
/// - Water surface elevation, shoreline wetness mask & RG tangent flow velocity map
#[allow(clippy::too_many_arguments)]
pub fn solve_hydrology(
    heights: &[f32],
    res: u32,
    river_threshold: f32,
    carve_depth: f32,
    carve_width: u32,
    lake_min_depth: f32,
    max_lake_depth: f32,
    routing: FlowRoutingMode,
    fill_pits: bool,
) -> HydrologyOutput {
    let n = res as usize;
    let total = n * n;
    if total == 0 || heights.len() != total {
        return HydrologyOutput {
            carved_heights: heights.to_vec(),
            filled_heights: heights.to_vec(),
            river_mask: vec![0.0; total],
            lake_depth: vec![0.0; total],
            water_surface_height: heights.to_vec(),
            shoreline_mask: vec![0.0; total],
            flow_velocity_rgba: vec![[0.5, 0.5, 0.0, 1.0]; total],
            river_polylines: Vec::new(),
        };
    }

    const DIRS: [(isize, isize); 8] = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (1, -1),
        (-1, 1),
        (1, 1),
    ];

    let mut filled = heights.to_vec();
    if fill_pits {
        let mut visited = vec![false; total];
        let mut heap = BinaryHeap::new();

        for y in 0..n {
            for x in 0..n {
                if x == 0 || y == 0 || x + 1 == n || y + 1 == n {
                    let idx = y * n + x;
                    visited[idx] = true;
                    heap.push(FloodCell {
                        elev: heights[idx],
                        idx,
                    });
                }
            }
        }

        while let Some(FloodCell { elev, idx }) = heap.pop() {
            let x = (idx % n) as isize;
            let y = (idx / n) as isize;
            for (dx, dy) in DIRS {
                let nx = x + dx;
                let ny = y + dy;
                if nx < 0 || ny < 0 || nx >= n as isize || ny >= n as isize {
                    continue;
                }
                let nidx = (ny as usize) * n + (nx as usize);
                if visited[nidx] {
                    continue;
                }
                visited[nidx] = true;
                let nh = heights[nidx].max(elev + 1e-5);
                filled[nidx] = nh;
                heap.push(FloodCell { elev: nh, idx: nidx });
            }
        }
    }

    // Lake depth normalized to [0..1]
    let max_ld = max_lake_depth.max(1e-4);
    let mut lake_depth = vec![0.0f32; total];
    for i in 0..total {
        let raw_d = (filled[i] - heights[i]).max(0.0);
        if raw_d >= lake_min_depth {
            lake_depth[i] = (raw_d / max_ld).clamp(0.0, 1.0);
        }
    }

    // Sort indices strictly descending by filled elevation for topological accumulation
    let mut order: Vec<usize> = (0..total).collect();
    order.sort_unstable_by(|&a, &b| filled[b].total_cmp(&filled[a]));

    let mut accum = vec![1.0f32; total];
    let mut flow_dir_xy = vec![[0.0f32; 2]; total];
    let mut d8_next = vec![None::<usize>; total];

    // Tarboton 1997 D-Infinity triangular facet definitions (e1 cardinal, e2 diagonal)
    const FACETS: [((isize, isize), (isize, isize)); 8] = [
        ((1, 0), (1, -1)),
        ((0, -1), (1, -1)),
        ((0, -1), (-1, -1)),
        ((-1, 0), (-1, -1)),
        ((-1, 0), (-1, 1)),
        ((0, 1), (-1, 1)),
        ((0, 1), (1, 1)),
        ((1, 0), (1, 1)),
    ];
    let quarter_pi = std::f32::consts::FRAC_PI_4;

    for &idx in &order {
        let x = (idx % n) as isize;
        let y = (idx / n) as isize;
        let h0 = filled[idx];

        // Compute steepest D8 neighbor for fallback and polyline tracing
        let mut best_d8_idx = None;
        let mut best_d8_slope = 0.0f32;
        let mut best_d8_vec = [0.0f32, 0.0f32];
        for (dx, dy) in DIRS {
            let nx = x + dx;
            let ny = y + dy;
            if nx < 0 || ny < 0 || nx >= n as isize || ny >= n as isize {
                continue;
            }
            let nidx = (ny as usize) * n + (nx as usize);
            let dist = if dx != 0 && dy != 0 { 1.414_213_5 } else { 1.0 };
            let slope = (h0 - filled[nidx]) / dist;
            if slope > best_d8_slope {
                best_d8_slope = slope;
                best_d8_idx = Some(nidx);
                best_d8_vec = [dx as f32 / dist, dy as f32 / dist];
            }
        }
        d8_next[idx] = best_d8_idx;

        match routing {
            FlowRoutingMode::D8 => {
                if let Some(target) = best_d8_idx {
                    accum[target] += accum[idx];
                    flow_dir_xy[idx] = best_d8_vec;
                }
            }
            FlowRoutingMode::DInfinity => {
                let mut best_s = 0.0f32;
                let mut best_w1 = 1.0f32;
                let mut best_n1 = None::<usize>;
                let mut best_n2 = None::<usize>;
                let mut best_vec = [0.0f32, 0.0f32];

                for &(d1, d2) in &FACETS {
                    let (nx1, ny1) = (x + d1.0, y + d1.1);
                    let (nx2, ny2) = (x + d2.0, y + d2.1);
                    if nx1 < 0 || ny1 < 0 || nx1 >= n as isize || ny1 >= n as isize {
                        continue;
                    }
                    let nidx1 = (ny1 as usize) * n + (nx1 as usize);
                    let s1 = h0 - filled[nidx1];
                    let in_bounds_2 = nx2 >= 0 && ny2 >= 0 && nx2 < n as isize && ny2 < n as isize;
                    if !in_bounds_2 {
                        if s1 > best_s {
                            best_s = s1;
                            best_w1 = 1.0;
                            best_n1 = Some(nidx1);
                            best_n2 = None;
                            best_vec = [d1.0 as f32, d1.1 as f32];
                        }
                        continue;
                    }
                    let nidx2 = (ny2 as usize) * n + (nx2 as usize);
                    let s2 = (h0 - filled[nidx2]) * std::f32::consts::FRAC_1_SQRT_2;
                    let sx = s1;
                    let sy = (filled[nidx1] - filled[nidx2]).max(0.0);
                    let (ang, s_mag) = if sx <= 0.0 && sy <= 0.0 {
                        continue;
                    } else if sx <= 0.0 {
                        (quarter_pi, s2.max(0.0))
                    } else {
                        let a = sy.atan2(sx);
                        if a < 0.0 {
                            (0.0, sx)
                        } else if a > quarter_pi {
                            (quarter_pi, s2.max(sx / std::f32::consts::SQRT_2))
                        } else {
                            (a, (sx * sx + sy * sy).sqrt())
                        }
                    };
                    if s_mag > best_s {
                        best_s = s_mag;
                        let frac = (ang / quarter_pi).clamp(0.0, 1.0);
                        best_w1 = 1.0 - frac;
                        best_n1 = Some(nidx1);
                        best_n2 = Some(nidx2);
                        let v = [
                            d1.0 as f32 * best_w1 + (d2.0 as f32) * frac,
                            d1.1 as f32 * best_w1 + (d2.1 as f32) * frac,
                        ];
                        let len = (v[0] * v[0] + v[1] * v[1]).sqrt().max(1e-5);
                        best_vec = [v[0] / len, v[1] / len];
                    }
                }

                if best_s > 0.0 {
                    let a_here = accum[idx];
                    if let Some(n1) = best_n1 {
                        accum[n1] += a_here * best_w1;
                    }
                    if let Some(n2) = best_n2 {
                        accum[n2] += a_here * (1.0 - best_w1);
                    }
                    flow_dir_xy[idx] = best_vec;
                } else if let Some(target) = best_d8_idx {
                    accum[target] += accum[idx];
                    flow_dir_xy[idx] = best_d8_vec;
                }
            }
        }
    }

    let max_log = (total as f32).ln().max(1.0);
    let thresh = river_threshold.clamp(0.05, 0.95);
    let mut river_mask = vec![0.0f32; total];
    let mut norm_accum = vec![0.0f32; total];
    for i in 0..total {
        let norm = (accum[i].ln() / max_log).clamp(0.0, 1.0);
        norm_accum[i] = norm;
        if norm > thresh {
            river_mask[i] = ((norm - thresh) / (1.0 - thresh).max(1e-4)).clamp(0.0, 1.0);
        }
    }

    // Smooth monotonic downhill riverbed + O(N) Felzenszwalb-Huttenlocher 2D Euclidean Distance Transform
    // propagates nearest river centerline index so channels carve smooth parabolic valleys instead of noisy ditches.
    let mut river_bed = filled.clone();
    for &idx in &order {
        if river_mask[idx] > 0.02 {
            let depth_scale = 0.55 + 0.65 * norm_accum[idx];
            let target = (filled[idx] - river_mask[idx].powf(1.1) * carve_depth * depth_scale).clamp(-2.0, 4.0);
            river_bed[idx] = target;
        }
    }
    // Enforce monotonic downhill riverbed along D8 drainage tree.
    for &idx in &order {
        if river_mask[idx] > 0.02 {
            if let Some(nxt) = d8_next[idx] {
                if river_mask[nxt] > 0.02 && river_bed[nxt] > river_bed[idx] {
                    river_bed[nxt] = river_bed[idx];
                }
            }
        }
    }
    // Gentle 1D downstream smoothing pass removes stair-stepped jumps.
    let smoothed_bed = {
        let mut out = river_bed.clone();
        for &idx in &order {
            if river_mask[idx] > 0.02 {
                if let Some(nxt) = d8_next[idx] {
                    if river_mask[nxt] > 0.02 {
                        let blended = river_bed[idx] * 0.35 + river_bed[nxt] * 0.65;
                        out[nxt] = out[nxt].min(blended);
                    }
                }
            }
        }
        out
    };
    let river_bed = smoothed_bed;

    let (dist_to_river, nearest_river) = euclidean_distance_transform_nearest(n, &river_mask, 0.02);

    let res_scale = (n as f32 / 512.0).max(0.5);
    let base_half_w = (carve_width as f32 + 1.0) * res_scale;
    let mut carved_heights = heights.to_vec();
    let mut widened_river = river_mask.clone();

    let has_any_river = nearest_river.iter().any(|&v| v != usize::MAX);
    if has_any_river && carve_depth > 1e-5 {
        for i in 0..total {
            let src_idx = nearest_river[i];
            if src_idx == usize::MAX {
                continue;
            }
            let r_val = river_mask[src_idx];
            let local_w = (base_half_w * (0.45 + 1.15 * r_val.sqrt())).max(0.75);
            let outer_w = local_w * 2.65;
            let d = dist_to_river[i];
            if d > outer_w {
                continue;
            }
            if d <= local_w {
                // Smooth parabolic riverbed inside channel bank.
                let t = (d / local_w).clamp(0.0, 1.0);
                let bed_blend = 1.0 - t * t;
                let h_cur = carved_heights[i];
                let h_tgt = river_bed[src_idx];
                let carve = (h_cur - h_tgt).max(0.0) * bed_blend;
                carved_heights[i] = (h_cur - carve).clamp(-2.0, 4.0);
                widened_river[i] = widened_river[i].max(r_val * (1.0 - t * t * 0.45));
            } else {
                // Hermite-blended valley wall & floodplain shoulder.
                let t = ((d - local_w) / (outer_w - local_w).max(1e-4)).clamp(0.0, 1.0);
                let s = t * t * (3.0 - 2.0 * t);
                let wall_blend = 1.0 - s;
                let h_cur = carved_heights[i];
                let h_tgt = river_bed[src_idx] + (h_cur - river_bed[src_idx]) * 0.35;
                if h_cur > h_tgt {
                    carved_heights[i] = (h_cur - (h_cur - h_tgt) * wall_blend * 0.65).clamp(-2.0, 4.0);
                }
            }
        }
    }
    let river_mask = widened_river;

    // Water surface elevation & Shoreline mask
    let mut water_surface_height = carved_heights.clone();
    let mut wet = vec![false; total];
    for i in 0..total {
        if lake_depth[i] > 1e-3 || river_mask[i] > 0.05 {
            wet[i] = true;
            water_surface_height[i] = filled[i].max(carved_heights[i]);
        }
    }

    let mut shoreline_mask = vec![0.0f32; total];
    for y in 0..n {
        for x in 0..n {
            let idx = y * n + x;
            if wet[idx] {
                continue;
            }
            let mut touches_wet = false;
            for (dx, dy) in DIRS {
                let nx = x as isize + dx;
                let ny = y as isize + dy;
                if nx >= 0 && ny >= 0 && nx < n as isize && ny < n as isize {
                    if wet[(ny as usize) * n + (nx as usize)] {
                        touches_wet = true;
                        break;
                    }
                }
            }
            if touches_wet {
                shoreline_mask[idx] = 1.0;
            }
        }
    }
    for _ in 0..2 {
        let prev = shoreline_mask.clone();
        for y in 0..n {
            for x in 0..n {
                let idx = y * n + x;
                if wet[idx] {
                    continue;
                }
                let mut best = prev[idx];
                for (dx, dy) in DIRS {
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    if nx >= 0 && ny >= 0 && nx < n as isize && ny < n as isize {
                        let d = if dx != 0 && dy != 0 { 0.45 } else { 0.62 };
                        best = best.max(prev[(ny as usize) * n + (nx as usize)] * d);
                    }
                }
                shoreline_mask[idx] = best.clamp(0.0, 1.0);
            }
        }
    }

    // Encode tangent-space RG Flow Velocity Map: R = 0.5 + 0.5*vx, G = 0.5 + 0.5*vy, B = normalized speed
    let mut flow_velocity_rgba = Vec::with_capacity(total);
    for i in 0..total {
        let v = flow_dir_xy[i];
        let spd = (norm_accum[i] * (0.25 + 0.75 * river_mask[i])).clamp(0.0, 1.0);
        flow_velocity_rgba.push([
            (0.5 + 0.5 * v[0] * spd).clamp(0.0, 1.0),
            (0.5 + 0.5 * v[1] * spd).clamp(0.0, 1.0),
            spd,
            1.0,
        ]);
    }

    // Connected River Polylines extraction from headwaters downstream
    let mut has_upstream_river = vec![false; total];
    for idx in 0..total {
        if river_mask[idx] > 0.05 {
            if let Some(nxt) = d8_next[idx] {
                has_upstream_river[nxt] = true;
            }
        }
    }
    let mut visited_poly = vec![false; total];
    let mut river_polylines = Vec::new();
    let denom = (n.saturating_sub(1)).max(1) as f32;
    for start in 0..total {
        if river_mask[start] <= 0.08 || has_upstream_river[start] || visited_poly[start] {
            continue;
        }
        let mut pts = Vec::new();
        let mut elevs = Vec::new();
        let mut cur = Some(start);
        while let Some(c) = cur {
            if visited_poly[c] {
                break;
            }
            visited_poly[c] = true;
            pts.push([(c % n) as f32 / denom, (c / n) as f32 / denom]);
            elevs.push(filled[c]);
            if river_polylines.len() > 256 || pts.len() >= n * 2 {
                break;
            }
            cur = d8_next[c].filter(|&nx| river_mask[nx] > 0.02);
        }
        if pts.len() >= 3 {
            enforce_monotonic_downhill(&mut elevs);
            let poly: Vec<[f32; 3]> = pts
                .into_iter()
                .zip(elevs)
                .map(|([u, v], z)| [u, v, z])
                .collect();
            river_polylines.push(poly);
        }
    }

    HydrologyOutput {
        carved_heights,
        filled_heights: filled,
        river_mask,
        lake_depth,
        water_surface_height,
        shoreline_mask,
        flow_velocity_rgba,
        river_polylines,
    }
}

/// 1D squared Euclidean distance transform (Felzenszwalb & Huttenlocher 2012) returning `(dist_sq, argmin_index)`.
fn edt_1d(f: &[f32], src_idx: &[usize], out_d: &mut [f32], out_i: &mut [usize]) {
    let n = f.len();
    let mut v = vec![0usize; n];
    let mut z = vec![0.0f32; n + 1];
    let mut k = 0usize;
    let mut initialized = false;

    for q in 0..n {
        if f[q] >= 1e18 {
            continue;
        }
        if !initialized {
            v[0] = q;
            z[0] = f32::NEG_INFINITY;
            z[1] = f32::INFINITY;
            k = 0;
            initialized = true;
            continue;
        }
        loop {
            let vk = v[k];
            let s = ((f[q] + (q * q) as f32) - (f[vk] + (vk * vk) as f32))
                / (2.0 * (q as f32 - vk as f32));
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
                    z[1] = f32::INFINITY;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f32::INFINITY;
                break;
            }
        }
    }

    if !initialized {
        out_d.fill(1e20);
        out_i.fill(usize::MAX);
        return;
    }

    let mut cur = 0usize;
    for q in 0..n {
        while z[cur + 1] < q as f32 {
            cur += 1;
        }
        let vk = v[cur];
        let diff = q as f32 - vk as f32;
        out_d[q] = diff * diff + f[vk];
        out_i[q] = src_idx[vk];
    }
}

/// Exact O(N) 2D Euclidean distance transform returning `(distance_px, nearest_seed_idx)`
/// for all pixels whose value in `mask` exceeds `threshold`.
pub(crate) fn euclidean_distance_transform_nearest(
    n: usize,
    mask: &[f32],
    threshold: f32,
) -> (Vec<f32>, Vec<usize>) {
    let total = n * n;
    let mut dist = vec![1e20f32; total];
    let mut nearest = vec![usize::MAX; total];
    if n == 0 || mask.len() != total {
        return (dist, nearest);
    }

    // Pass 1: columns
    let mut col_f = vec![0.0f32; n];
    let mut col_src = vec![usize::MAX; n];
    let mut col_d = vec![0.0f32; n];
    let mut col_i = vec![usize::MAX; n];
    for x in 0..n {
        for y in 0..n {
            let idx = y * n + x;
            if mask[idx] > threshold {
                col_f[y] = 0.0;
                col_src[y] = idx;
            } else {
                col_f[y] = 1e20;
                col_src[y] = usize::MAX;
            }
        }
        edt_1d(&col_f, &col_src, &mut col_d, &mut col_i);
        for y in 0..n {
            let idx = y * n + x;
            dist[idx] = col_d[y];
            nearest[idx] = col_i[y];
        }
    }

    // Pass 2: rows
    let mut row_f = vec![0.0f32; n];
    let mut row_src = vec![usize::MAX; n];
    let mut row_d = vec![0.0f32; n];
    let mut row_i = vec![usize::MAX; n];
    for y in 0..n {
        let base = y * n;
        for x in 0..n {
            row_f[x] = dist[base + x];
            row_src[x] = nearest[base + x];
        }
        edt_1d(&row_f, &row_src, &mut row_d, &mut row_i);
        for x in 0..n {
            dist[base + x] = row_d[x].max(0.0).sqrt();
            nearest[base + x] = row_i[x];
        }
    }

    (dist, nearest)
}
