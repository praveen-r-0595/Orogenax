use std::cmp::Ordering;
use std::collections::BinaryHeap;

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

/// Priority-Flood depression fill (Barnes et al. 2014) + D8 steepest-descent drainage solver.
/// Returns `(carved_heights, river_mask, lake_depth)`.
pub fn solve_rivers_and_lakes(
    heights: &[f32],
    res: u32,
    river_threshold: f32,
    carve_depth: f32,
    carve_width: u32,
    lake_min_depth: f32,
    max_lake_depth: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let n = res as usize;
    let total = n * n;
    if total == 0 || heights.len() != total {
        return (heights.to_vec(), vec![0.0; total], vec![0.0; total]);
    }

    let mut filled = heights.to_vec();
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

    // Lake depth normalized to [0..1]
    let max_ld = max_lake_depth.max(1e-4);
    let mut lake_depth = vec![0.0f32; total];
    for i in 0..total {
        let raw_d = (filled[i] - heights[i]).max(0.0);
        if raw_d >= lake_min_depth {
            lake_depth[i] = (raw_d / max_ld).clamp(0.0, 1.0);
        }
    }

    // D8 flow direction + accumulation sorted descending by filled elevation
    let mut order: Vec<usize> = (0..total).collect();
    order.sort_unstable_by(|&a, &b| filled[b].total_cmp(&filled[a]));

    let mut accum = vec![1.0f32; total];
    for &idx in &order {
        let x = (idx % n) as isize;
        let y = (idx / n) as isize;
        let h0 = filled[idx];
        let mut best_idx = None;
        let mut best_slope = 0.0f32;

        for (dx, dy) in DIRS {
            let nx = x + dx;
            let ny = y + dy;
            if nx < 0 || ny < 0 || nx >= n as isize || ny >= n as isize {
                continue;
            }
            let nidx = (ny as usize) * n + (nx as usize);
            let dist = if dx != 0 && dy != 0 { 1.414_213_5 } else { 1.0 };
            let slope = (h0 - filled[nidx]) / dist;
            if slope > best_slope {
                best_slope = slope;
                best_idx = Some(nidx);
            }
        }
        if let Some(target) = best_idx {
            accum[target] += accum[idx];
        }
    }

    let max_log = (total as f32).ln().max(1.0);
    let thresh = river_threshold.clamp(0.05, 0.95);
    let mut river_mask = vec![0.0f32; total];
    for i in 0..total {
        let norm = (accum[i].ln() / max_log).clamp(0.0, 1.0);
        if norm > thresh {
            river_mask[i] = ((norm - thresh) / (1.0 - thresh).max(1e-4)).clamp(0.0, 1.0);
        }
    }

    // Smooth/widen river mask for natural channels
    let passes = carve_width.clamp(0, 6);
    for _ in 0..passes {
        let prev = river_mask.clone();
        for y in 0..n {
            for x in 0..n {
                let mut sum = 0.0f32;
                let mut cnt = 0.0f32;
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        let nx = x as isize + dx;
                        let ny = y as isize + dy;
                        if nx >= 0 && ny >= 0 && nx < n as isize && ny < n as isize {
                            let w = if dx == 0 && dy == 0 { 2.0 } else { 1.0 };
                            sum += prev[(ny as usize) * n + (nx as usize)] * w;
                            cnt += w;
                        }
                    }
                }
                let avg = sum / cnt.max(1.0);
                let idx = y * n + x;
                river_mask[idx] = prev[idx].max(avg * 0.92).clamp(0.0, 1.0);
            }
        }
    }

    let mut out_h = heights.to_vec();
    for i in 0..total {
        let r = river_mask[i];
        if r > 1e-4 {
            out_h[i] = (out_h[i] - r.powf(1.3) * carve_depth).clamp(-2.0, 4.0);
        }
    }

    (out_h, river_mask, lake_depth)
}
